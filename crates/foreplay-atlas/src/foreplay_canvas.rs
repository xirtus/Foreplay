// SPDX-License-Identifier: GPL-3.0-only
//! Foreplay Canvas — Clean-room AI Map & Content Builder (`foreplay-atlas`).
//!
//! Spec-first, pure-Rust workspace for human + agent collaborative map and content
//! creation: canvases/subcanvases (`CanvasBoard`), typed content cards (`CanvasCard`),
//! ordered stacks (`CanvasDeck`), cycle-checked DAG links (`CanvasLink`), 3D viewport
//! spatial pins (`SpatialPin3D`), toolshelf with local-model hooks (`CanvasToolshelf`),
//! atomic 1-click-undoable `CanvasTransaction`s bridging `IrScene` via `EditorCommand`,
//! deterministic FNV-1a workspace digests, JSON save/load, and structured MCP tool schemas.

use foreplay_ir::{EditorCommand, IrError, IrNode, IrScene, IrValue, NodeId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use thiserror::Error;

// -----------------------------------------------------------------------------
// 1. Typed Identifiers & Errors
// -----------------------------------------------------------------------------

/// Stable identifier for a `CanvasBoard` (root canvas or subcanvas).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct CanvasBoardId(pub u64);

/// Stable identifier for a `CanvasCard`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct CanvasCardId(pub u64);

/// Stable identifier for a `CanvasDeck`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct CanvasDeckId(pub u64);

/// Stable identifier for a directed `CanvasLink`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct CanvasLinkId(pub u64);

/// Stable identifier for a `SpatialPin3D` anchored in world space.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct SpatialPinId(pub u64);

/// Errors emitted by Foreplay Canvas operations, DAG validation, transactions, or JSON codec.
#[derive(Clone, PartialEq, Eq, Debug, Error)]
pub enum CanvasError {
    #[error("canvas board not found: {0:?}")]
    BoardNotFound(CanvasBoardId),
    #[error("canvas board already exists: {0:?}")]
    BoardAlreadyExists(CanvasBoardId),
    #[error("canvas card not found: {0:?}")]
    CardNotFound(CanvasCardId),
    #[error("canvas card already exists: {0:?}")]
    CardAlreadyExists(CanvasCardId),
    #[error("canvas deck not found: {0:?}")]
    DeckNotFound(CanvasDeckId),
    #[error("canvas deck already exists: {0:?}")]
    DeckAlreadyExists(CanvasDeckId),
    #[error("canvas link not found: {0:?}")]
    LinkNotFound(CanvasLinkId),
    #[error("canvas link already exists: {0:?}")]
    LinkAlreadyExists(CanvasLinkId),
    #[error("spatial pin not found: {0:?}")]
    SpatialPinNotFound(SpatialPinId),
    #[error("spatial pin already exists: {0:?}")]
    SpatialPinAlreadyExists(SpatialPinId),
    #[error("DAG cycle detected when linking {from:?} -> {to:?}")]
    CycleDetected {
        from: CanvasCardId,
        to: CanvasCardId,
    },
    #[error("invalid canvas argument: {0}")]
    InvalidArgument(String),
    #[error("scene required to plan or apply scene-mutating canvas transaction")]
    SceneRequired,
    #[error("IR scene mutation failed: {0}")]
    IrFailed(String),
    #[error("JSON parse error: {0}")]
    JsonParseError(String),
}

impl From<IrError> for CanvasError {
    fn from(err: IrError) -> Self {
        Self::IrFailed(err.to_string())
    }
}

// -----------------------------------------------------------------------------
// 2. Core Canvas Data Model
// -----------------------------------------------------------------------------

/// Render pass captured from the live 3D viewport.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum ViewportPassKind {
    Lit,
    Depth,
    Normal,
    Wireframe,
}

impl ViewportPassKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lit => "Lit",
            Self::Depth => "Depth",
            Self::Normal => "Normal",
            Self::Wireframe => "Wireframe",
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, CanvasError> {
        match s {
            "Lit" => Ok(Self::Lit),
            "Depth" => Ok(Self::Depth),
            "Normal" => Ok(Self::Normal),
            "Wireframe" => Ok(Self::Wireframe),
            other => Err(CanvasError::JsonParseError(format!(
                "unknown ViewportPassKind: {other}"
            ))),
        }
    }
}

/// Camera pose in Foreplay's right-handed Y-up meter coordinate space.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CameraPose3D {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub fov_deg: f32,
}

impl Default for CameraPose3D {
    fn default() -> Self {
        Self {
            position: [0.0, 2.0, 5.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: 60.0,
        }
    }
}

/// World-space 3D anchor pairing a surface hit, camera pose, and viewport render pass.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SpatialPin3D {
    pub id: SpatialPinId,
    pub label: String,
    pub world_position: [f32; 3],
    pub world_normal: [f32; 3],
    pub camera_pose: CameraPose3D,
    pub pass_type: ViewportPassKind,
    pub target_node_id: Option<NodeId>,
}

/// Asset family produced by a generative or local-model tool card.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum GeneratedAssetKind {
    Image,
    Mesh,
    GaussianSplat,
    Audio,
    Video,
}

impl GeneratedAssetKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "Image",
            Self::Mesh => "Mesh",
            Self::GaussianSplat => "GaussianSplat",
            Self::Audio => "Audio",
            Self::Video => "Video",
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, CanvasError> {
        match s {
            "Image" => Ok(Self::Image),
            "Mesh" => Ok(Self::Mesh),
            "GaussianSplat" => Ok(Self::GaussianSplat),
            "Audio" => Ok(Self::Audio),
            "Video" => Ok(Self::Video),
            other => Err(CanvasError::JsonParseError(format!(
                "unknown GeneratedAssetKind: {other}"
            ))),
        }
    }
}

/// Execution lifecycle for an `AgentTask` card.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum AgentTaskStatus {
    Pending,
    AwaitingApproval,
    Running,
    Completed,
    Failed,
}

impl AgentTaskStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "Pending",
            Self::AwaitingApproval => "AwaitingApproval",
            Self::Running => "Running",
            Self::Completed => "Completed",
            Self::Failed => "Failed",
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, CanvasError> {
        match s {
            "Pending" => Ok(Self::Pending),
            "AwaitingApproval" => Ok(Self::AwaitingApproval),
            "Running" => Ok(Self::Running),
            "Completed" => Ok(Self::Completed),
            "Failed" => Ok(Self::Failed),
            other => Err(CanvasError::JsonParseError(format!(
                "unknown AgentTaskStatus: {other}"
            ))),
        }
    }
}

/// Provenance metadata retained on every card for traceability and version-as-card history.
#[derive(Clone, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct CardProvenance {
    pub author: String,
    pub tool_id: Option<String>,
    pub source_cards: Vec<CanvasCardId>,
    pub revision: u32,
}

/// Typed content payload carried by a `CanvasCard`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum CanvasCardKind {
    Prompt {
        text: String,
        negative_prompt: Option<String>,
        model_hint: Option<String>,
    },
    ReferenceImage {
        asset_path: String,
        width: u32,
        height: u32,
        source_linked: bool,
    },
    ViewportCapture {
        pin_id: SpatialPinId,
        pass: ViewportPassKind,
        resolution: [u32; 2],
        capture_uri: String,
        linked_annotation_cards: Vec<CanvasCardId>,
    },
    SpatialAnnotation {
        pin_id: SpatialPinId,
        label: String,
        prompt_override: Option<String>,
        mask_radius_m: f32,
        group: String,
    },
    GeneratedAsset {
        asset_kind: GeneratedAssetKind,
        uri: String,
        seed: u64,
        placed_node_id: Option<NodeId>,
        world_position: Option<[f32; 3]>,
    },
    PcgRule {
        rule_name: String,
        seed_path: String,
        density: f32,
        parameters: BTreeMap<String, String>,
    },
    AgentTask {
        agent_role: String,
        instruction: String,
        status: AgentTaskStatus,
        requires_approval: bool,
        approved: bool,
    },
    ArborGenome {
        species_id: String,
        seed: u64,
        genome_uri: String,
        crown_shyness: f32,
        apical_dominance: f32,
        phototropism: f32,
        max_age_years: f32,
        parameters: BTreeMap<String, String>,
    },
    StandBiomeGraph {
        biome_id: String,
        sector_bounds_min: [f32; 3],
        sector_bounds_max: [f32; 3],
        density_per_ha: f32,
        canopy_layers: u32,
        soil_moisture: f32,
        slope_limit_deg: f32,
    },
    NiagaraModuleGraph {
        emitter_name: String,
        module_stage: String,
        wind_velocity: [f32; 3],
        turbulence_strength: f32,
        grid_resolution: [u32; 3],
        bytecode_hash: u64,
    },
    GenesisEpochTimeline {
        epoch_label: String,
        epoch_years: f32,
        climate_moisture: f32,
        fire_disturbance_rate: f32,
        pinned: bool,
        target_stand_node: Option<NodeId>,
    },
    PhotoToDnaExtract {
        source_image_card: Option<CanvasCardId>,
        sam_mask_model: String,
        depth_model: String,
        extracted_species: String,
        confidence: f32,
        recipe_uri: String,
    },
}

/// Single node on a `CanvasBoard`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CanvasCard {
    pub id: CanvasCardId,
    pub title: String,
    pub position: [f32; 2],
    pub size: [f32; 2],
    pub kind: CanvasCardKind,
    pub tags: Vec<String>,
    pub provenance: CardProvenance,
}

impl CanvasCard {
    /// Creates a new card with sensible default dimensions and initial revision 1.
    pub fn new(
        id: CanvasCardId,
        title: impl Into<String>,
        position: [f32; 2],
        kind: CanvasCardKind,
    ) -> Self {
        Self {
            id,
            title: title.into(),
            position,
            size: [280.0, 180.0],
            kind,
            tags: Vec::new(),
            provenance: CardProvenance {
                author: "creator".into(),
                tool_id: None,
                source_cards: Vec::new(),
                revision: 1,
            },
        }
    }
}

/// Ordered stack of cards representing batch outputs or versioned iterations.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CanvasDeck {
    pub id: CanvasDeckId,
    pub name: String,
    pub card_ids: Vec<CanvasCardId>,
    pub active_index: usize,
    pub position: [f32; 2],
}

impl CanvasDeck {
    pub fn new(id: CanvasDeckId, name: impl Into<String>, position: [f32; 2]) -> Self {
        Self {
            id,
            name: name.into(),
            card_ids: Vec::new(),
            active_index: 0,
            position,
        }
    }

    /// Returns the currently selected card in the stack, if any.
    pub fn active_card(&self) -> Option<CanvasCardId> {
        self.card_ids.get(self.active_index).copied()
    }
}

/// Directed DAG edge connecting an output port of `from_card` to an input port of `to_card`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct CanvasLink {
    pub id: CanvasLinkId,
    pub from_card: CanvasCardId,
    pub from_port: String,
    pub to_card: CanvasCardId,
    pub to_port: String,
    pub label: String,
}

/// A canvas or subcanvas containing cards, decks, cycle-free DAG links, and 3D spatial pins.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CanvasBoard {
    pub id: CanvasBoardId,
    pub name: String,
    pub parent_board_id: Option<CanvasBoardId>,
    pub cards: BTreeMap<CanvasCardId, CanvasCard>,
    pub decks: BTreeMap<CanvasDeckId, CanvasDeck>,
    pub links: BTreeMap<CanvasLinkId, CanvasLink>,
    pub spatial_pins: BTreeMap<SpatialPinId, SpatialPin3D>,
}

impl CanvasBoard {
    pub fn new(
        id: CanvasBoardId,
        name: impl Into<String>,
        parent_board_id: Option<CanvasBoardId>,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            parent_board_id,
            cards: BTreeMap::new(),
            decks: BTreeMap::new(),
            links: BTreeMap::new(),
            spatial_pins: BTreeMap::new(),
        }
    }

    /// Checks whether adding a directed edge `from -> to` would introduce a cycle.
    pub fn would_create_cycle(&self, from: CanvasCardId, to: CanvasCardId) -> bool {
        if from == to {
            return true;
        }
        // Build outgoing adjacency list from existing links.
        let mut adj: BTreeMap<CanvasCardId, Vec<CanvasCardId>> = BTreeMap::new();
        for link in self.links.values() {
            adj.entry(link.from_card).or_default().push(link.to_card);
        }
        // If `from` is already reachable from `to`, adding `from -> to` closes a cycle.
        let mut visited: BTreeSet<CanvasCardId> = BTreeSet::new();
        let mut queue: VecDeque<CanvasCardId> = VecDeque::new();
        visited.insert(to);
        queue.push_back(to);
        while let Some(curr) = queue.pop_front() {
            if curr == from {
                return true;
            }
            if let Some(nexts) = adj.get(&curr) {
                for &next in nexts {
                    if visited.insert(next) {
                        queue.push_back(next);
                    }
                }
            }
        }
        false
    }

    /// Validates and inserts a directed link, rejecting missing endpoints or cycles.
    pub fn add_link(&mut self, link: CanvasLink) -> Result<(), CanvasError> {
        if self.links.contains_key(&link.id) {
            return Err(CanvasError::LinkAlreadyExists(link.id));
        }
        if !self.cards.contains_key(&link.from_card) {
            return Err(CanvasError::CardNotFound(link.from_card));
        }
        if !self.cards.contains_key(&link.to_card) {
            return Err(CanvasError::CardNotFound(link.to_card));
        }
        if self.would_create_cycle(link.from_card, link.to_card) {
            return Err(CanvasError::CycleDetected {
                from: link.from_card,
                to: link.to_card,
            });
        }
        self.links.insert(link.id, link);
        Ok(())
    }

    /// Computes a deterministic topological execution order (Kahn's algorithm with `BTreeSet`).
    pub fn topological_order(&self) -> Result<Vec<CanvasCardId>, CanvasError> {
        let mut indegree: BTreeMap<CanvasCardId, usize> =
            self.cards.keys().map(|&id| (id, 0)).collect();
        let mut adj: BTreeMap<CanvasCardId, Vec<CanvasCardId>> = BTreeMap::new();
        for link in self.links.values() {
            if indegree.contains_key(&link.from_card) && indegree.contains_key(&link.to_card) {
                adj.entry(link.from_card).or_default().push(link.to_card);
                *indegree.entry(link.to_card).or_insert(0) += 1;
            }
        }

        let mut ready: BTreeSet<CanvasCardId> = indegree
            .iter()
            .filter_map(|(&id, &deg)| if deg == 0 { Some(id) } else { None })
            .collect();
        let mut order = Vec::with_capacity(self.cards.len());

        while let Some(curr) = ready.pop_first() {
            order.push(curr);
            if let Some(neighbors) = adj.get(&curr) {
                for &next in neighbors {
                    if let Some(deg) = indegree.get_mut(&next) {
                        *deg -= 1;
                        if *deg == 0 {
                            ready.insert(next);
                        }
                    }
                }
            }
        }

        if order.len() != self.cards.len() {
            // Defensive fallback if links were deserialized with a cycle.
            let first_cyclic = self
                .links
                .values()
                .next()
                .map(|l| (l.from_card, l.to_card))
                .unwrap_or((CanvasCardId(0), CanvasCardId(0)));
            return Err(CanvasError::CycleDetected {
                from: first_cyclic.0,
                to: first_cyclic.1,
            });
        }

        Ok(order)
    }
}

// -----------------------------------------------------------------------------
// 3. Toolshelf & Agent Workflow
// -----------------------------------------------------------------------------

/// Functional category on the Foreplay Canvas toolshelf.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum CanvasToolCategory {
    Image,
    Video,
    Mesh,
    GaussianSplat,
    Audio,
    Viewport,
    SpatialAnnotation,
    PcgWorld,
    Agent,
    ArborGenome,
    StandBiomeGraph,
    NiagaraModuleGraph,
    GenesisEpochTimeline,
    PhotoToDnaExtract,
}

impl CanvasToolCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "Image",
            Self::Video => "Video",
            Self::Mesh => "Mesh",
            Self::GaussianSplat => "GaussianSplat",
            Self::Audio => "Audio",
            Self::Viewport => "Viewport",
            Self::SpatialAnnotation => "SpatialAnnotation",
            Self::PcgWorld => "PcgWorld",
            Self::Agent => "Agent",
            Self::ArborGenome => "ArborGenome",
            Self::StandBiomeGraph => "StandBiomeGraph",
            Self::NiagaraModuleGraph => "NiagaraModuleGraph",
            Self::GenesisEpochTimeline => "GenesisEpochTimeline",
            Self::PhotoToDnaExtract => "PhotoToDnaExtract",
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, CanvasError> {
        match s {
            "Image" => Ok(Self::Image),
            "Video" => Ok(Self::Video),
            "Mesh" => Ok(Self::Mesh),
            "GaussianSplat" => Ok(Self::GaussianSplat),
            "Audio" => Ok(Self::Audio),
            "Viewport" => Ok(Self::Viewport),
            "SpatialAnnotation" => Ok(Self::SpatialAnnotation),
            "PcgWorld" => Ok(Self::PcgWorld),
            "Agent" => Ok(Self::Agent),
            "ArborGenome" => Ok(Self::ArborGenome),
            "StandBiomeGraph" => Ok(Self::StandBiomeGraph),
            "NiagaraModuleGraph" => Ok(Self::NiagaraModuleGraph),
            "GenesisEpochTimeline" => Ok(Self::GenesisEpochTimeline),
            "PhotoToDnaExtract" => Ok(Self::PhotoToDnaExtract),
            other => Err(CanvasError::JsonParseError(format!(
                "unknown CanvasToolCategory: {other}"
            ))),
        }
    }
}

/// Declarative tool descriptor registered on the `CanvasToolshelf`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct CanvasToolSpec {
    pub id: String,
    pub name: String,
    pub category: CanvasToolCategory,
    pub description: String,
    pub local_model_hook: Option<String>,
    pub requires_approval: bool,
    pub input_ports: Vec<String>,
    pub output_ports: Vec<String>,
}

/// Registry of canvas tools (including local-model ONNX hooks and world-placement tools).
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct CanvasToolshelf {
    pub tools: BTreeMap<String, CanvasToolSpec>,
}

impl Default for CanvasToolshelf {
    fn default() -> Self {
        Self::default_studio()
    }
}

impl CanvasToolshelf {
    /// Builds the canonical Foreplay Canvas toolshelf covering capture, spatial annotation,
    /// local ONNX segmentation/depth hooks, asset generation, PCG rules, and scene placement.
    pub fn default_studio() -> Self {
        let specs = vec![
            CanvasToolSpec {
                id: "viewport.capture_pass".into(),
                name: "Viewport Pass Capture".into(),
                category: CanvasToolCategory::Viewport,
                description: "Captures Lit, Depth, Normal, or Wireframe render pass anchored to a 3D camera pose.".into(),
                local_model_hook: None,
                requires_approval: false,
                input_ports: vec!["camera_pose".into()],
                output_ports: vec!["capture_card".into(), "spatial_pin".into()],
            },
            CanvasToolSpec {
                id: "spatial.annotate_mask".into(),
                name: "Spatial Annotation Overlay".into(),
                category: CanvasToolCategory::SpatialAnnotation,
                description: "Pins a 3D world-space prompt/mask overlay linked to a viewport capture.".into(),
                local_model_hook: Some("sam-2.1-onnx".into()),
                requires_approval: false,
                input_ports: vec!["capture_card".into(), "spatial_pin".into()],
                output_ports: vec!["annotation_card".into(), "mask_uri".into()],
            },
            CanvasToolSpec {
                id: "local.depth_estimate".into(),
                name: "Local Depth Estimation".into(),
                category: CanvasToolCategory::Image,
                description: "Estimates metric depth maps from reference or viewport images via local ONNX sidecar.".into(),
                local_model_hook: Some("depth-anything-3-onnx".into()),
                requires_approval: false,
                input_ports: vec!["image".into()],
                output_ports: vec!["depth_map".into()],
            },
            CanvasToolSpec {
                id: "gen.prompt_to_image".into(),
                name: "Concept Image Generator".into(),
                category: CanvasToolCategory::Image,
                description: "Generates concept or texture sheets from prompt + reference + viewport pass inputs.".into(),
                local_model_hook: None,
                requires_approval: false,
                input_ports: vec!["prompt".into(), "reference".into(), "depth_map".into()],
                output_ports: vec!["image_deck".into()],
            },
            CanvasToolSpec {
                id: "gen.image_to_mesh".into(),
                name: "3D Prop Mesh Generator".into(),
                category: CanvasToolCategory::Mesh,
                description: "Reconstructs a clean PBR prop mesh from approved reference/concept cards.".into(),
                local_model_hook: None,
                requires_approval: true,
                input_ports: vec!["image".into(), "prompt".into()],
                output_ports: vec!["mesh_asset".into()],
            },
            CanvasToolSpec {
                id: "gen.splat_reconstruct".into(),
                name: "Gaussian Splat Reconstructor".into(),
                category: CanvasToolCategory::GaussianSplat,
                description: "Produces a 3D Gaussian Splat asset from multi-view viewport or reference captures.".into(),
                local_model_hook: None,
                requires_approval: true,
                input_ports: vec!["image_deck".into()],
                output_ports: vec!["splat_asset".into()],
            },
            CanvasToolSpec {
                id: "pcg.rule_scatter".into(),
                name: "PCG Biome & Prop Rule".into(),
                category: CanvasToolCategory::PcgWorld,
                description: "Authors deterministic SeedPath PCG scatter rules driven by spatial annotations.".into(),
                local_model_hook: None,
                requires_approval: true,
                input_ports: vec!["annotation_card".into(), "mesh_asset".into()],
                output_ports: vec!["pcg_rule".into()],
            },
            CanvasToolSpec {
                id: "world.place_prop".into(),
                name: "Place Generated Prop in Scene".into(),
                category: CanvasToolCategory::Agent,
                description: "Places a generated asset into IrScene coordinates via an invertible EditorCommand.".into(),
                local_model_hook: None,
                requires_approval: true,
                input_ports: vec!["mesh_asset".into(), "spatial_pin".into()],
                output_ports: vec!["ir_node".into()],
            },
            CanvasToolSpec {
                id: "arbor.genome_author".into(),
                name: "Arbor Genome".into(),
                category: CanvasToolCategory::ArborGenome,
                description: "Authors botanical growth DNA (crown shyness, apical dominance, phototropism).".into(),
                local_model_hook: None,
                requires_approval: false,
                input_ports: vec!["photo_dna".into()],
                output_ports: vec!["arbor_genome".into()],
            },
            CanvasToolSpec {
                id: "arbor.stand_biome".into(),
                name: "Stand Biome Graph".into(),
                category: CanvasToolCategory::StandBiomeGraph,
                description: "Composes forest stand density, canopy layers, moisture, and sector bounds.".into(),
                local_model_hook: None,
                requires_approval: true,
                input_ports: vec!["arbor_genome".into(), "niagara_wind".into(), "genesis_epoch".into()],
                output_ports: vec!["arbor_stand".into()],
            },
            CanvasToolSpec {
                id: "arbor.niagara_wind".into(),
                name: "Niagara LBM Wind".into(),
                category: CanvasToolCategory::NiagaraModuleGraph,
                description: "Drives foliage wind gusts, curl turbulence, and VectorVM particle stages.".into(),
                local_model_hook: None,
                requires_approval: false,
                input_ports: vec!["arbor_stand".into()],
                output_ports: vec!["niagara_wind".into()],
            },
            CanvasToolSpec {
                id: "arbor.genesis_epoch".into(),
                name: "Genesis Epoch Timeline".into(),
                category: CanvasToolCategory::GenesisEpochTimeline,
                description: "Scrubs forest stand succession across decades and disturbance epochs.".into(),
                local_model_hook: None,
                requires_approval: false,
                input_ports: vec!["arbor_stand".into()],
                output_ports: vec!["genesis_epoch".into()],
            },
            CanvasToolSpec {
                id: "arbor.photo_to_dna".into(),
                name: "Photo to Arbor DNA".into(),
                category: CanvasToolCategory::PhotoToDnaExtract,
                description: "Extracts botanical species DNA from reference/viewport images via SAM 2.1 + Depth Anything 3.".into(),
                local_model_hook: Some("sam-2.1-onnx+depth-anything-3-onnx".into()),
                requires_approval: false,
                input_ports: vec!["image".into(), "mask_uri".into(), "depth_map".into()],
                output_ports: vec!["photo_dna".into(), "arbor_genome".into()],
            },
        ];

        let tools = specs.into_iter().map(|s| (s.id.clone(), s)).collect();
        Self { tools }
    }

    pub fn get(&self, tool_id: &str) -> Option<&CanvasToolSpec> {
        self.tools.get(tool_id)
    }

    pub fn tools_in_category(&self, category: CanvasToolCategory) -> Vec<&CanvasToolSpec> {
        self.tools
            .values()
            .filter(|t| t.category == category)
            .collect()
    }

    /// Returns the progressive primary dock pills for Arbor workflows (strictly `<= 5`).
    pub fn arbor_primary_dock_pills(&self) -> Vec<&CanvasToolSpec> {
        self.tools
            .values()
            .filter(|t| {
                matches!(
                    t.category,
                    CanvasToolCategory::ArborGenome
                        | CanvasToolCategory::StandBiomeGraph
                        | CanvasToolCategory::NiagaraModuleGraph
                        | CanvasToolCategory::GenesisEpochTimeline
                        | CanvasToolCategory::PhotoToDnaExtract
                )
            })
            .take(5)
            .collect()
    }
}

/// High-level action planned by a human creator or AI agent into a `CanvasTransaction`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum CanvasAgentAction {
    AddCard {
        board_id: CanvasBoardId,
        card: CanvasCard,
    },
    MoveCard {
        board_id: CanvasBoardId,
        card_id: CanvasCardId,
        new_position: [f32; 2],
    },
    DeleteCard {
        board_id: CanvasBoardId,
        card_id: CanvasCardId,
    },
    ConnectCards {
        board_id: CanvasBoardId,
        link: CanvasLink,
    },
    DisconnectCards {
        board_id: CanvasBoardId,
        link_id: CanvasLinkId,
    },
    CreateDeck {
        board_id: CanvasBoardId,
        deck: CanvasDeck,
    },
    AddCardToDeck {
        board_id: CanvasBoardId,
        deck_id: CanvasDeckId,
        card_id: CanvasCardId,
    },
    DeleteDeck {
        board_id: CanvasBoardId,
        deck_id: CanvasDeckId,
    },
    AddSpatialPin {
        board_id: CanvasBoardId,
        pin: SpatialPin3D,
    },
    DeleteSpatialPin {
        board_id: CanvasBoardId,
        pin_id: SpatialPinId,
    },
    /// Captures a viewport render pass, creates its `SpatialPin3D`, `ViewportCapture` card,
    /// `SpatialAnnotation` card, and links them in one atomic step.
    CaptureViewportWithAnnotation {
        board_id: CanvasBoardId,
        pin: SpatialPin3D,
        capture_card_id: CanvasCardId,
        annotation_card_id: CanvasCardId,
        link_id: CanvasLinkId,
        capture_title: String,
        capture_uri: String,
        resolution: [u32; 2],
        annotation_label: String,
        prompt_override: Option<String>,
        mask_radius_m: f32,
        group: String,
    },
    /// Places a generated prop card into `IrScene` coordinates via an invertible `EditorCommand`,
    /// and updates the card's `placed_node_id` & `world_position` provenance.
    PlaceGeneratedPropInScene {
        board_id: CanvasBoardId,
        card_id: CanvasCardId,
        prop_name: String,
        class_name: String,
        world_position: [f32; 3],
        world_normal: [f32; 3],
        parent: Option<NodeId>,
        asset_uri: String,
    },
}

/// Low-level invertible mutation applied to a `CanvasBoard`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum CanvasOp {
    InsertCard {
        board_id: CanvasBoardId,
        card: CanvasCard,
    },
    RemoveCard {
        board_id: CanvasBoardId,
        card_id: CanvasCardId,
    },
    ReplaceCard {
        board_id: CanvasBoardId,
        card: CanvasCard,
    },
    InsertLink {
        board_id: CanvasBoardId,
        link: CanvasLink,
    },
    RemoveLink {
        board_id: CanvasBoardId,
        link_id: CanvasLinkId,
    },
    InsertDeck {
        board_id: CanvasBoardId,
        deck: CanvasDeck,
    },
    RemoveDeck {
        board_id: CanvasBoardId,
        deck_id: CanvasDeckId,
    },
    ReplaceDeck {
        board_id: CanvasBoardId,
        deck: CanvasDeck,
    },
    InsertSpatialPin {
        board_id: CanvasBoardId,
        pin: SpatialPin3D,
    },
    RemoveSpatialPin {
        board_id: CanvasBoardId,
        pin_id: SpatialPinId,
    },
}

/// Atomic, 1-click-undoable canvas + `IrScene` transaction batch.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CanvasTransaction {
    pub id: u64,
    pub label: String,
    pub approved: bool,
    pub forward_ops: Vec<CanvasOp>,
    pub inverse_ops: Vec<CanvasOp>,
    pub scene_commands: Vec<EditorCommand>,
    pub scene_inverse_commands: Vec<EditorCommand>,
    pub summary: String,
}

impl CanvasTransaction {
    /// Returns the forward `IrScene` mutations wrapped as a single `EditorCommand::Batch`.
    pub fn as_editor_batch(&self) -> Option<EditorCommand> {
        if self.scene_commands.is_empty() {
            None
        } else {
            Some(EditorCommand::Batch {
                label: self.label.clone(),
                commands: self.scene_commands.clone(),
            })
        }
    }
}

/// Root Foreplay Canvas workspace with boards, toolshelf, undo/redo history, digest & JSON I/O.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CanvasWorkspace {
    pub id: String,
    pub name: String,
    pub active_board_id: CanvasBoardId,
    pub boards: BTreeMap<CanvasBoardId, CanvasBoard>,
    pub toolshelf: CanvasToolshelf,
    pub undo_stack: Vec<CanvasTransaction>,
    pub redo_stack: Vec<CanvasTransaction>,
    next_tx_id: u64,
}

impl CanvasWorkspace {
    /// Creates a new workspace with a default root board (`CanvasBoardId(1)`).
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        let root_id = CanvasBoardId(1);
        let mut boards = BTreeMap::new();
        boards.insert(root_id, CanvasBoard::new(root_id, "Root Canvas", None));
        Self {
            id: id.into(),
            name: name.into(),
            active_board_id: root_id,
            boards,
            toolshelf: CanvasToolshelf::default_studio(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            next_tx_id: 1,
        }
    }

    /// Creates and registers an additional board or subcanvas.
    pub fn create_board(
        &mut self,
        id: CanvasBoardId,
        name: impl Into<String>,
        parent_board_id: Option<CanvasBoardId>,
    ) -> Result<(), CanvasError> {
        if self.boards.contains_key(&id) {
            return Err(CanvasError::BoardAlreadyExists(id));
        }
        if let Some(parent) = parent_board_id
            && !self.boards.contains_key(&parent)
        {
            return Err(CanvasError::BoardNotFound(parent));
        }
        self.boards
            .insert(id, CanvasBoard::new(id, name, parent_board_id));
        Ok(())
    }

    pub fn board(&self, id: CanvasBoardId) -> Option<&CanvasBoard> {
        self.boards.get(&id)
    }

    pub fn active_board(&self) -> Option<&CanvasBoard> {
        self.boards.get(&self.active_board_id)
    }

    /// Plans and validates an atomic `CanvasTransaction` from high-level `CanvasAgentAction`s
    /// without mutating `self` or `scene`.
    pub fn plan_transaction(
        &self,
        label: impl Into<String>,
        actions: &[CanvasAgentAction],
        scene: Option<&IrScene>,
    ) -> Result<CanvasTransaction, CanvasError> {
        let label_str = label.into();
        if actions.is_empty() {
            return Err(CanvasError::InvalidArgument(
                "transaction actions cannot be empty".into(),
            ));
        }

        let mut staged_boards = self.boards.clone();
        let mut staged_scene = scene.cloned();
        let mut forward_ops = Vec::new();
        let mut inverse_ops = Vec::new();
        let mut scene_commands = Vec::new();
        let mut scene_inverse_commands = Vec::new();
        let mut summary_parts = Vec::with_capacity(actions.len());

        for action in actions {
            match action {
                CanvasAgentAction::AddCard { board_id, card } => {
                    let board = staged_boards
                        .get_mut(board_id)
                        .ok_or(CanvasError::BoardNotFound(*board_id))?;
                    if board.cards.contains_key(&card.id) {
                        return Err(CanvasError::CardAlreadyExists(card.id));
                    }
                    board.cards.insert(card.id, card.clone());
                    forward_ops.push(CanvasOp::InsertCard {
                        board_id: *board_id,
                        card: card.clone(),
                    });
                    inverse_ops.push(CanvasOp::RemoveCard {
                        board_id: *board_id,
                        card_id: card.id,
                    });
                    summary_parts.push(format!("add card '{}'", card.title));
                }
                CanvasAgentAction::MoveCard {
                    board_id,
                    card_id,
                    new_position,
                } => {
                    if !new_position[0].is_finite() || !new_position[1].is_finite() {
                        return Err(CanvasError::InvalidArgument(
                            "card position must be finite".into(),
                        ));
                    }
                    let board = staged_boards
                        .get_mut(board_id)
                        .ok_or(CanvasError::BoardNotFound(*board_id))?;
                    let old_card = board
                        .cards
                        .get(card_id)
                        .cloned()
                        .ok_or(CanvasError::CardNotFound(*card_id))?;
                    let mut new_card = old_card.clone();
                    new_card.position = *new_position;
                    board.cards.insert(*card_id, new_card.clone());
                    forward_ops.push(CanvasOp::ReplaceCard {
                        board_id: *board_id,
                        card: new_card,
                    });
                    inverse_ops.push(CanvasOp::ReplaceCard {
                        board_id: *board_id,
                        card: old_card,
                    });
                    summary_parts.push(format!("move card {:?}", card_id));
                }
                CanvasAgentAction::DeleteCard { board_id, card_id } => {
                    let board = staged_boards
                        .get_mut(board_id)
                        .ok_or(CanvasError::BoardNotFound(*board_id))?;
                    let old_card = board
                        .cards
                        .remove(card_id)
                        .ok_or(CanvasError::CardNotFound(*card_id))?;

                    // Remove incident links first so undo restores card before links.
                    let incident_links: Vec<CanvasLink> = board
                        .links
                        .values()
                        .filter(|l| l.from_card == *card_id || l.to_card == *card_id)
                        .cloned()
                        .collect();
                    for link in &incident_links {
                        board.links.remove(&link.id);
                        forward_ops.push(CanvasOp::RemoveLink {
                            board_id: *board_id,
                            link_id: link.id,
                        });
                    }

                    // Remove card references from any decks.
                    let affected_decks: Vec<CanvasDeck> = board
                        .decks
                        .values()
                        .filter(|d| d.card_ids.contains(card_id))
                        .cloned()
                        .collect();
                    for old_deck in &affected_decks {
                        let mut new_deck = old_deck.clone();
                        new_deck.card_ids.retain(|id| id != card_id);
                        if new_deck.active_index >= new_deck.card_ids.len() {
                            new_deck.active_index = new_deck.card_ids.len().saturating_sub(1);
                        }
                        board.decks.insert(new_deck.id, new_deck.clone());
                        forward_ops.push(CanvasOp::ReplaceDeck {
                            board_id: *board_id,
                            deck: new_deck,
                        });
                    }

                    forward_ops.push(CanvasOp::RemoveCard {
                        board_id: *board_id,
                        card_id: *card_id,
                    });

                    // Push inverses in forward order (we reverse `inverse_ops` at the end,
                    // so card is re-inserted first, then decks, then links).
                    for link in incident_links {
                        inverse_ops.push(CanvasOp::InsertLink {
                            board_id: *board_id,
                            link,
                        });
                    }
                    for old_deck in affected_decks {
                        inverse_ops.push(CanvasOp::ReplaceDeck {
                            board_id: *board_id,
                            deck: old_deck,
                        });
                    }
                    inverse_ops.push(CanvasOp::InsertCard {
                        board_id: *board_id,
                        card: old_card,
                    });
                    summary_parts.push(format!("delete card {:?}", card_id));
                }
                CanvasAgentAction::ConnectCards { board_id, link } => {
                    let board = staged_boards
                        .get_mut(board_id)
                        .ok_or(CanvasError::BoardNotFound(*board_id))?;
                    board.add_link(link.clone())?;
                    forward_ops.push(CanvasOp::InsertLink {
                        board_id: *board_id,
                        link: link.clone(),
                    });
                    inverse_ops.push(CanvasOp::RemoveLink {
                        board_id: *board_id,
                        link_id: link.id,
                    });
                    summary_parts.push(format!("connect {:?}->{:?}", link.from_card, link.to_card));
                }
                CanvasAgentAction::DisconnectCards { board_id, link_id } => {
                    let board = staged_boards
                        .get_mut(board_id)
                        .ok_or(CanvasError::BoardNotFound(*board_id))?;
                    let old_link = board
                        .links
                        .remove(link_id)
                        .ok_or(CanvasError::LinkNotFound(*link_id))?;
                    forward_ops.push(CanvasOp::RemoveLink {
                        board_id: *board_id,
                        link_id: *link_id,
                    });
                    inverse_ops.push(CanvasOp::InsertLink {
                        board_id: *board_id,
                        link: old_link,
                    });
                    summary_parts.push(format!("disconnect link {:?}", link_id));
                }
                CanvasAgentAction::CreateDeck { board_id, deck } => {
                    let board = staged_boards
                        .get_mut(board_id)
                        .ok_or(CanvasError::BoardNotFound(*board_id))?;
                    if board.decks.contains_key(&deck.id) {
                        return Err(CanvasError::DeckAlreadyExists(deck.id));
                    }
                    for &cid in &deck.card_ids {
                        if !board.cards.contains_key(&cid) {
                            return Err(CanvasError::CardNotFound(cid));
                        }
                    }
                    board.decks.insert(deck.id, deck.clone());
                    forward_ops.push(CanvasOp::InsertDeck {
                        board_id: *board_id,
                        deck: deck.clone(),
                    });
                    inverse_ops.push(CanvasOp::RemoveDeck {
                        board_id: *board_id,
                        deck_id: deck.id,
                    });
                    summary_parts.push(format!("create deck '{}'", deck.name));
                }
                CanvasAgentAction::AddCardToDeck {
                    board_id,
                    deck_id,
                    card_id,
                } => {
                    let board = staged_boards
                        .get_mut(board_id)
                        .ok_or(CanvasError::BoardNotFound(*board_id))?;
                    if !board.cards.contains_key(card_id) {
                        return Err(CanvasError::CardNotFound(*card_id));
                    }
                    let old_deck = board
                        .decks
                        .get(deck_id)
                        .cloned()
                        .ok_or(CanvasError::DeckNotFound(*deck_id))?;
                    let mut new_deck = old_deck.clone();
                    if !new_deck.card_ids.contains(card_id) {
                        new_deck.card_ids.push(*card_id);
                    }
                    board.decks.insert(*deck_id, new_deck.clone());
                    forward_ops.push(CanvasOp::ReplaceDeck {
                        board_id: *board_id,
                        deck: new_deck,
                    });
                    inverse_ops.push(CanvasOp::ReplaceDeck {
                        board_id: *board_id,
                        deck: old_deck,
                    });
                    summary_parts.push(format!("push {:?} to deck {:?}", card_id, deck_id));
                }
                CanvasAgentAction::DeleteDeck { board_id, deck_id } => {
                    let board = staged_boards
                        .get_mut(board_id)
                        .ok_or(CanvasError::BoardNotFound(*board_id))?;
                    let old_deck = board
                        .decks
                        .remove(deck_id)
                        .ok_or(CanvasError::DeckNotFound(*deck_id))?;
                    forward_ops.push(CanvasOp::RemoveDeck {
                        board_id: *board_id,
                        deck_id: *deck_id,
                    });
                    inverse_ops.push(CanvasOp::InsertDeck {
                        board_id: *board_id,
                        deck: old_deck,
                    });
                    summary_parts.push(format!("delete deck {:?}", deck_id));
                }
                CanvasAgentAction::AddSpatialPin { board_id, pin } => {
                    let board = staged_boards
                        .get_mut(board_id)
                        .ok_or(CanvasError::BoardNotFound(*board_id))?;
                    if board.spatial_pins.contains_key(&pin.id) {
                        return Err(CanvasError::SpatialPinAlreadyExists(pin.id));
                    }
                    board.spatial_pins.insert(pin.id, pin.clone());
                    forward_ops.push(CanvasOp::InsertSpatialPin {
                        board_id: *board_id,
                        pin: pin.clone(),
                    });
                    inverse_ops.push(CanvasOp::RemoveSpatialPin {
                        board_id: *board_id,
                        pin_id: pin.id,
                    });
                    summary_parts.push(format!("add spatial pin '{}'", pin.label));
                }
                CanvasAgentAction::DeleteSpatialPin { board_id, pin_id } => {
                    let board = staged_boards
                        .get_mut(board_id)
                        .ok_or(CanvasError::BoardNotFound(*board_id))?;
                    let old_pin = board
                        .spatial_pins
                        .remove(pin_id)
                        .ok_or(CanvasError::SpatialPinNotFound(*pin_id))?;
                    forward_ops.push(CanvasOp::RemoveSpatialPin {
                        board_id: *board_id,
                        pin_id: *pin_id,
                    });
                    inverse_ops.push(CanvasOp::InsertSpatialPin {
                        board_id: *board_id,
                        pin: old_pin,
                    });
                    summary_parts.push(format!("delete spatial pin {:?}", pin_id));
                }
                CanvasAgentAction::CaptureViewportWithAnnotation {
                    board_id,
                    pin,
                    capture_card_id,
                    annotation_card_id,
                    link_id,
                    capture_title,
                    capture_uri,
                    resolution,
                    annotation_label,
                    prompt_override,
                    mask_radius_m,
                    group,
                } => {
                    let board = staged_boards
                        .get_mut(board_id)
                        .ok_or(CanvasError::BoardNotFound(*board_id))?;
                    if board.spatial_pins.contains_key(&pin.id) {
                        return Err(CanvasError::SpatialPinAlreadyExists(pin.id));
                    }
                    if board.cards.contains_key(capture_card_id) {
                        return Err(CanvasError::CardAlreadyExists(*capture_card_id));
                    }
                    if board.cards.contains_key(annotation_card_id) {
                        return Err(CanvasError::CardAlreadyExists(*annotation_card_id));
                    }
                    if capture_card_id == annotation_card_id {
                        return Err(CanvasError::CycleDetected {
                            from: *capture_card_id,
                            to: *annotation_card_id,
                        });
                    }
                    if board.links.contains_key(link_id) {
                        return Err(CanvasError::LinkAlreadyExists(*link_id));
                    }

                    let mut capture_card = CanvasCard::new(
                        *capture_card_id,
                        capture_title.clone(),
                        [0.0, 0.0],
                        CanvasCardKind::ViewportCapture {
                            pin_id: pin.id,
                            pass: pin.pass_type,
                            resolution: *resolution,
                            capture_uri: capture_uri.clone(),
                            linked_annotation_cards: vec![*annotation_card_id],
                        },
                    );
                    capture_card.provenance.tool_id = Some("viewport.capture_pass".into());

                    let mut annotation_card = CanvasCard::new(
                        *annotation_card_id,
                        annotation_label.clone(),
                        [320.0, 0.0],
                        CanvasCardKind::SpatialAnnotation {
                            pin_id: pin.id,
                            label: annotation_label.clone(),
                            prompt_override: prompt_override.clone(),
                            mask_radius_m: *mask_radius_m,
                            group: group.clone(),
                        },
                    );
                    annotation_card.provenance.tool_id = Some("spatial.annotate_mask".into());
                    annotation_card.provenance.source_cards = vec![*capture_card_id];

                    let link = CanvasLink {
                        id: *link_id,
                        from_card: *capture_card_id,
                        from_port: "capture_card".into(),
                        to_card: *annotation_card_id,
                        to_port: "capture_card".into(),
                        label: format!("annotates ({})", pin.pass_type.as_str()),
                    };

                    board.spatial_pins.insert(pin.id, pin.clone());
                    board.cards.insert(capture_card.id, capture_card.clone());
                    board
                        .cards
                        .insert(annotation_card.id, annotation_card.clone());
                    board.add_link(link.clone())?;

                    forward_ops.push(CanvasOp::InsertSpatialPin {
                        board_id: *board_id,
                        pin: pin.clone(),
                    });
                    forward_ops.push(CanvasOp::InsertCard {
                        board_id: *board_id,
                        card: capture_card,
                    });
                    forward_ops.push(CanvasOp::InsertCard {
                        board_id: *board_id,
                        card: annotation_card,
                    });
                    forward_ops.push(CanvasOp::InsertLink {
                        board_id: *board_id,
                        link,
                    });

                    // Push inverses in forward order (reversed at end -> unlink, remove cards, remove pin).
                    inverse_ops.push(CanvasOp::RemoveSpatialPin {
                        board_id: *board_id,
                        pin_id: pin.id,
                    });
                    inverse_ops.push(CanvasOp::RemoveCard {
                        board_id: *board_id,
                        card_id: *capture_card_id,
                    });
                    inverse_ops.push(CanvasOp::RemoveCard {
                        board_id: *board_id,
                        card_id: *annotation_card_id,
                    });
                    inverse_ops.push(CanvasOp::RemoveLink {
                        board_id: *board_id,
                        link_id: *link_id,
                    });

                    summary_parts.push(format!(
                        "capture {} pass + annotate '{}'",
                        pin.pass_type.as_str(),
                        annotation_label
                    ));
                }
                CanvasAgentAction::PlaceGeneratedPropInScene {
                    board_id,
                    card_id,
                    prop_name,
                    class_name,
                    world_position,
                    world_normal,
                    parent,
                    asset_uri,
                } => {
                    let scene_mut = staged_scene.as_mut().ok_or(CanvasError::SceneRequired)?;
                    if let Some(parent_id) = parent
                        && !scene_mut.nodes.contains_key(parent_id)
                    {
                        return Err(CanvasError::IrFailed(format!(
                            "parent node not found: {parent_id:?}"
                        )));
                    }
                    let board = staged_boards
                        .get_mut(board_id)
                        .ok_or(CanvasError::BoardNotFound(*board_id))?;
                    let old_card = board
                        .cards
                        .get(card_id)
                        .cloned()
                        .ok_or(CanvasError::CardNotFound(*card_id))?;

                    let new_node_id = next_free_node_id(scene_mut);
                    let mut properties = BTreeMap::new();
                    properties.insert("position".into(), IrValue::Vec3(*world_position));
                    properties.insert("surface_normal".into(), IrValue::Vec3(*world_normal));
                    properties.insert(
                        "canvas_asset_uri".into(),
                        IrValue::ResourcePath(asset_uri.clone()),
                    );
                    properties.insert("canvas_card_id".into(), IrValue::I64(card_id.0 as i64));

                    let node = IrNode {
                        id: new_node_id,
                        name: prop_name.clone(),
                        class_name: class_name.clone(),
                        parent: *parent,
                        instance_scene: Some(asset_uri.clone()),
                        properties,
                        groups: vec!["foreplay_canvas_placed".into()],
                    };

                    let insert_cmd = EditorCommand::InsertNode { node };
                    insert_cmd.apply(scene_mut)?;
                    scene_inverse_commands.push(insert_cmd.inverse());
                    scene_commands.push(insert_cmd);

                    let mut updated_card = old_card.clone();
                    if let CanvasCardKind::GeneratedAsset {
                        placed_node_id,
                        world_position: card_world_pos,
                        ..
                    } = &mut updated_card.kind
                    {
                        *placed_node_id = Some(new_node_id);
                        *card_world_pos = Some(*world_position);
                    }
                    updated_card.provenance.revision =
                        updated_card.provenance.revision.saturating_add(1);
                    board.cards.insert(*card_id, updated_card.clone());

                    forward_ops.push(CanvasOp::ReplaceCard {
                        board_id: *board_id,
                        card: updated_card,
                    });
                    inverse_ops.push(CanvasOp::ReplaceCard {
                        board_id: *board_id,
                        card: old_card,
                    });

                    summary_parts.push(format!(
                        "place prop '{}' at [{:.2}, {:.2}, {:.2}]",
                        prop_name, world_position[0], world_position[1], world_position[2]
                    ));
                }
            }
        }

        inverse_ops.reverse();
        scene_inverse_commands.reverse();

        Ok(CanvasTransaction {
            id: self.next_tx_id,
            label: label_str,
            approved: true,
            forward_ops,
            inverse_ops,
            scene_commands,
            scene_inverse_commands,
            summary: summary_parts.join("; "),
        })
    }

    /// Atomically commits a planned `CanvasTransaction` onto the workspace (and optional `IrScene`).
    /// If any operation fails, neither `self` nor `scene` is mutated.
    pub fn commit_transaction(
        &mut self,
        tx: CanvasTransaction,
        scene: Option<&mut IrScene>,
    ) -> Result<(), CanvasError> {
        if !tx.scene_commands.is_empty() && scene.is_none() {
            return Err(CanvasError::SceneRequired);
        }

        let mut staged_boards = self.boards.clone();
        apply_canvas_ops(&mut staged_boards, &tx.forward_ops)?;

        if let Some(scene_ref) = scene {
            let mut staged_scene = scene_ref.clone();
            for cmd in &tx.scene_commands {
                cmd.apply(&mut staged_scene)?;
            }
            *scene_ref = staged_scene;
        }

        self.boards = staged_boards;
        self.next_tx_id = self.next_tx_id.max(tx.id.saturating_add(1));
        self.undo_stack.push(tx);
        self.redo_stack.clear();
        Ok(())
    }

    /// Undoes the most recent committed `CanvasTransaction` atomically across canvas + `IrScene`.
    pub fn undo(
        &mut self,
        scene: Option<&mut IrScene>,
    ) -> Result<Option<CanvasTransaction>, CanvasError> {
        let Some(tx) = self.undo_stack.pop() else {
            return Ok(None);
        };
        if !tx.scene_inverse_commands.is_empty() && scene.is_none() {
            self.undo_stack.push(tx);
            return Err(CanvasError::SceneRequired);
        }

        let mut staged_boards = self.boards.clone();
        if let Err(err) = apply_canvas_ops(&mut staged_boards, &tx.inverse_ops) {
            self.undo_stack.push(tx);
            return Err(err);
        }

        if let Some(scene_ref) = scene {
            let mut staged_scene = scene_ref.clone();
            for cmd in &tx.scene_inverse_commands {
                if let Err(err) = cmd.apply(&mut staged_scene) {
                    self.undo_stack.push(tx);
                    return Err(err.into());
                }
            }
            *scene_ref = staged_scene;
        }

        self.boards = staged_boards;
        self.redo_stack.push(tx.clone());
        Ok(Some(tx))
    }

    /// Redoes the most recently undone `CanvasTransaction` atomically across canvas + `IrScene`.
    pub fn redo(
        &mut self,
        scene: Option<&mut IrScene>,
    ) -> Result<Option<CanvasTransaction>, CanvasError> {
        let Some(tx) = self.redo_stack.pop() else {
            return Ok(None);
        };
        if !tx.scene_commands.is_empty() && scene.is_none() {
            self.redo_stack.push(tx);
            return Err(CanvasError::SceneRequired);
        }

        let mut staged_boards = self.boards.clone();
        if let Err(err) = apply_canvas_ops(&mut staged_boards, &tx.forward_ops) {
            self.redo_stack.push(tx);
            return Err(err);
        }

        if let Some(scene_ref) = scene {
            let mut staged_scene = scene_ref.clone();
            for cmd in &tx.scene_commands {
                if let Err(err) = cmd.apply(&mut staged_scene) {
                    self.redo_stack.push(tx);
                    return Err(err.into());
                }
            }
            *scene_ref = staged_scene;
        }

        self.boards = staged_boards;
        self.undo_stack.push(tx.clone());
        Ok(Some(tx))
    }

    /// Computes a deterministic 64-bit FNV-1a digest over the canonical workspace state
    /// (metadata, boards, cards, decks, links, spatial pins, and toolshelf).
    pub fn digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str(&self.id);
        h.write_str(&self.name);
        h.write_u64(self.active_board_id.0);
        h.write_u64(self.boards.len() as u64);

        for board in self.boards.values() {
            h.write_u64(board.id.0);
            h.write_str(&board.name);
            h.write_opt_u64(board.parent_board_id.map(|b| b.0));

            h.write_u64(board.cards.len() as u64);
            for card in board.cards.values() {
                h.write_u64(card.id.0);
                h.write_str(&card.title);
                h.write_f32(card.position[0]);
                h.write_f32(card.position[1]);
                h.write_f32(card.size[0]);
                h.write_f32(card.size[1]);
                h.write_u64(card.tags.len() as u64);
                for tag in &card.tags {
                    h.write_str(tag);
                }
                h.write_str(&card.provenance.author);
                h.write_opt_str(card.provenance.tool_id.as_deref());
                h.write_u64(card.provenance.source_cards.len() as u64);
                for src in &card.provenance.source_cards {
                    h.write_u64(src.0);
                }
                h.write_u32(card.provenance.revision);

                match &card.kind {
                    CanvasCardKind::Prompt {
                        text,
                        negative_prompt,
                        model_hint,
                    } => {
                        h.write_u8(1);
                        h.write_str(text);
                        h.write_opt_str(negative_prompt.as_deref());
                        h.write_opt_str(model_hint.as_deref());
                    }
                    CanvasCardKind::ReferenceImage {
                        asset_path,
                        width,
                        height,
                        source_linked,
                    } => {
                        h.write_u8(2);
                        h.write_str(asset_path);
                        h.write_u32(*width);
                        h.write_u32(*height);
                        h.write_u8(u8::from(*source_linked));
                    }
                    CanvasCardKind::ViewportCapture {
                        pin_id,
                        pass,
                        resolution,
                        capture_uri,
                        linked_annotation_cards,
                    } => {
                        h.write_u8(3);
                        h.write_u64(pin_id.0);
                        h.write_str(pass.as_str());
                        h.write_u32(resolution[0]);
                        h.write_u32(resolution[1]);
                        h.write_str(capture_uri);
                        h.write_u64(linked_annotation_cards.len() as u64);
                        for ann in linked_annotation_cards {
                            h.write_u64(ann.0);
                        }
                    }
                    CanvasCardKind::SpatialAnnotation {
                        pin_id,
                        label,
                        prompt_override,
                        mask_radius_m,
                        group,
                    } => {
                        h.write_u8(4);
                        h.write_u64(pin_id.0);
                        h.write_str(label);
                        h.write_opt_str(prompt_override.as_deref());
                        h.write_f32(*mask_radius_m);
                        h.write_str(group);
                    }
                    CanvasCardKind::GeneratedAsset {
                        asset_kind,
                        uri,
                        seed,
                        placed_node_id,
                        world_position,
                    } => {
                        h.write_u8(5);
                        h.write_str(asset_kind.as_str());
                        h.write_str(uri);
                        h.write_u64(*seed);
                        match placed_node_id {
                            Some(nid) => {
                                h.write_u8(1);
                                h.write_u32(nid.index);
                                h.write_u32(nid.generation.get());
                            }
                            None => h.write_u8(0),
                        }
                        match world_position {
                            Some(pos) => {
                                h.write_u8(1);
                                h.write_f32(pos[0]);
                                h.write_f32(pos[1]);
                                h.write_f32(pos[2]);
                            }
                            None => h.write_u8(0),
                        }
                    }
                    CanvasCardKind::PcgRule {
                        rule_name,
                        seed_path,
                        density,
                        parameters,
                    } => {
                        h.write_u8(6);
                        h.write_str(rule_name);
                        h.write_str(seed_path);
                        h.write_f32(*density);
                        h.write_u64(parameters.len() as u64);
                        for (k, v) in parameters {
                            h.write_str(k);
                            h.write_str(v);
                        }
                    }
                    CanvasCardKind::AgentTask {
                        agent_role,
                        instruction,
                        status,
                        requires_approval,
                        approved,
                    } => {
                        h.write_u8(7);
                        h.write_str(agent_role);
                        h.write_str(instruction);
                        h.write_str(status.as_str());
                        h.write_u8(u8::from(*requires_approval));
                        h.write_u8(u8::from(*approved));
                    }
                    CanvasCardKind::ArborGenome {
                        species_id,
                        seed,
                        genome_uri,
                        crown_shyness,
                        apical_dominance,
                        phototropism,
                        max_age_years,
                        parameters,
                    } => {
                        h.write_u8(8);
                        h.write_str(species_id);
                        h.write_u64(*seed);
                        h.write_str(genome_uri);
                        h.write_f32(*crown_shyness);
                        h.write_f32(*apical_dominance);
                        h.write_f32(*phototropism);
                        h.write_f32(*max_age_years);
                        h.write_u64(parameters.len() as u64);
                        for (k, v) in parameters {
                            h.write_str(k);
                            h.write_str(v);
                        }
                    }
                    CanvasCardKind::StandBiomeGraph {
                        biome_id,
                        sector_bounds_min,
                        sector_bounds_max,
                        density_per_ha,
                        canopy_layers,
                        soil_moisture,
                        slope_limit_deg,
                    } => {
                        h.write_u8(9);
                        h.write_str(biome_id);
                        for c in sector_bounds_min {
                            h.write_f32(*c);
                        }
                        for c in sector_bounds_max {
                            h.write_f32(*c);
                        }
                        h.write_f32(*density_per_ha);
                        h.write_u32(*canopy_layers);
                        h.write_f32(*soil_moisture);
                        h.write_f32(*slope_limit_deg);
                    }
                    CanvasCardKind::NiagaraModuleGraph {
                        emitter_name,
                        module_stage,
                        wind_velocity,
                        turbulence_strength,
                        grid_resolution,
                        bytecode_hash,
                    } => {
                        h.write_u8(10);
                        h.write_str(emitter_name);
                        h.write_str(module_stage);
                        for c in wind_velocity {
                            h.write_f32(*c);
                        }
                        h.write_f32(*turbulence_strength);
                        for r in grid_resolution {
                            h.write_u32(*r);
                        }
                        h.write_u64(*bytecode_hash);
                    }
                    CanvasCardKind::GenesisEpochTimeline {
                        epoch_label,
                        epoch_years,
                        climate_moisture,
                        fire_disturbance_rate,
                        pinned,
                        target_stand_node,
                    } => {
                        h.write_u8(11);
                        h.write_str(epoch_label);
                        h.write_f32(*epoch_years);
                        h.write_f32(*climate_moisture);
                        h.write_f32(*fire_disturbance_rate);
                        h.write_u8(u8::from(*pinned));
                        match target_stand_node {
                            Some(nid) => {
                                h.write_u8(1);
                                h.write_u32(nid.index);
                                h.write_u32(nid.generation.get());
                            }
                            None => h.write_u8(0),
                        }
                    }
                    CanvasCardKind::PhotoToDnaExtract {
                        source_image_card,
                        sam_mask_model,
                        depth_model,
                        extracted_species,
                        confidence,
                        recipe_uri,
                    } => {
                        h.write_u8(12);
                        h.write_opt_u64(source_image_card.map(|c| c.0));
                        h.write_str(sam_mask_model);
                        h.write_str(depth_model);
                        h.write_str(extracted_species);
                        h.write_f32(*confidence);
                        h.write_str(recipe_uri);
                    }
                }
            }

            h.write_u64(board.decks.len() as u64);
            for deck in board.decks.values() {
                h.write_u64(deck.id.0);
                h.write_str(&deck.name);
                h.write_u64(deck.active_index as u64);
                h.write_f32(deck.position[0]);
                h.write_f32(deck.position[1]);
                h.write_u64(deck.card_ids.len() as u64);
                for cid in &deck.card_ids {
                    h.write_u64(cid.0);
                }
            }

            h.write_u64(board.links.len() as u64);
            for link in board.links.values() {
                h.write_u64(link.id.0);
                h.write_u64(link.from_card.0);
                h.write_str(&link.from_port);
                h.write_u64(link.to_card.0);
                h.write_str(&link.to_port);
                h.write_str(&link.label);
            }

            h.write_u64(board.spatial_pins.len() as u64);
            for pin in board.spatial_pins.values() {
                h.write_u64(pin.id.0);
                h.write_str(&pin.label);
                for c in pin.world_position {
                    h.write_f32(c);
                }
                for c in pin.world_normal {
                    h.write_f32(c);
                }
                for c in pin.camera_pose.position {
                    h.write_f32(c);
                }
                for c in pin.camera_pose.forward {
                    h.write_f32(c);
                }
                for c in pin.camera_pose.up {
                    h.write_f32(c);
                }
                h.write_f32(pin.camera_pose.fov_deg);
                h.write_str(pin.pass_type.as_str());
                match pin.target_node_id {
                    Some(nid) => {
                        h.write_u8(1);
                        h.write_u32(nid.index);
                        h.write_u32(nid.generation.get());
                    }
                    None => h.write_u8(0),
                }
            }
        }

        h.write_u64(self.toolshelf.tools.len() as u64);
        for tool in self.toolshelf.tools.values() {
            h.write_str(&tool.id);
            h.write_str(&tool.name);
            h.write_str(tool.category.as_str());
            h.write_opt_str(tool.local_model_hook.as_deref());
            h.write_u8(u8::from(tool.requires_approval));
        }

        h.finish()
    }

    /// Serializes the workspace (boards, cards, decks, links, spatial pins, toolshelf) to canonical JSON.
    pub fn to_json(&self) -> String {
        json_codec::workspace_to_json(self)
    }

    /// Parses a `CanvasWorkspace` from canonical JSON, validating board references and DAG acyclicity.
    pub fn from_json(input: &str) -> Result<Self, CanvasError> {
        json_codec::workspace_from_json(input)
    }
}

fn apply_canvas_ops(
    boards: &mut BTreeMap<CanvasBoardId, CanvasBoard>,
    ops: &[CanvasOp],
) -> Result<(), CanvasError> {
    for op in ops {
        match op {
            CanvasOp::InsertCard { board_id, card } => {
                let board = boards
                    .get_mut(board_id)
                    .ok_or(CanvasError::BoardNotFound(*board_id))?;
                if board.cards.contains_key(&card.id) {
                    return Err(CanvasError::CardAlreadyExists(card.id));
                }
                board.cards.insert(card.id, card.clone());
            }
            CanvasOp::RemoveCard { board_id, card_id } => {
                let board = boards
                    .get_mut(board_id)
                    .ok_or(CanvasError::BoardNotFound(*board_id))?;
                board
                    .cards
                    .remove(card_id)
                    .ok_or(CanvasError::CardNotFound(*card_id))?;
            }
            CanvasOp::ReplaceCard { board_id, card } => {
                let board = boards
                    .get_mut(board_id)
                    .ok_or(CanvasError::BoardNotFound(*board_id))?;
                if !board.cards.contains_key(&card.id) {
                    return Err(CanvasError::CardNotFound(card.id));
                }
                board.cards.insert(card.id, card.clone());
            }
            CanvasOp::InsertLink { board_id, link } => {
                let board = boards
                    .get_mut(board_id)
                    .ok_or(CanvasError::BoardNotFound(*board_id))?;
                board.add_link(link.clone())?;
            }
            CanvasOp::RemoveLink { board_id, link_id } => {
                let board = boards
                    .get_mut(board_id)
                    .ok_or(CanvasError::BoardNotFound(*board_id))?;
                board
                    .links
                    .remove(link_id)
                    .ok_or(CanvasError::LinkNotFound(*link_id))?;
            }
            CanvasOp::InsertDeck { board_id, deck } => {
                let board = boards
                    .get_mut(board_id)
                    .ok_or(CanvasError::BoardNotFound(*board_id))?;
                if board.decks.contains_key(&deck.id) {
                    return Err(CanvasError::DeckAlreadyExists(deck.id));
                }
                board.decks.insert(deck.id, deck.clone());
            }
            CanvasOp::RemoveDeck { board_id, deck_id } => {
                let board = boards
                    .get_mut(board_id)
                    .ok_or(CanvasError::BoardNotFound(*board_id))?;
                board
                    .decks
                    .remove(deck_id)
                    .ok_or(CanvasError::DeckNotFound(*deck_id))?;
            }
            CanvasOp::ReplaceDeck { board_id, deck } => {
                let board = boards
                    .get_mut(board_id)
                    .ok_or(CanvasError::BoardNotFound(*board_id))?;
                if !board.decks.contains_key(&deck.id) {
                    return Err(CanvasError::DeckNotFound(deck.id));
                }
                board.decks.insert(deck.id, deck.clone());
            }
            CanvasOp::InsertSpatialPin { board_id, pin } => {
                let board = boards
                    .get_mut(board_id)
                    .ok_or(CanvasError::BoardNotFound(*board_id))?;
                if board.spatial_pins.contains_key(&pin.id) {
                    return Err(CanvasError::SpatialPinAlreadyExists(pin.id));
                }
                board.spatial_pins.insert(pin.id, pin.clone());
            }
            CanvasOp::RemoveSpatialPin { board_id, pin_id } => {
                let board = boards
                    .get_mut(board_id)
                    .ok_or(CanvasError::BoardNotFound(*board_id))?;
                board
                    .spatial_pins
                    .remove(pin_id)
                    .ok_or(CanvasError::SpatialPinNotFound(*pin_id))?;
            }
        }
    }
    Ok(())
}

fn next_free_node_id(scene: &IrScene) -> NodeId {
    let next_index = scene
        .nodes
        .keys()
        .map(|id| id.index)
        .max()
        .map_or(1, |max_idx| max_idx.saturating_add(1));
    NodeId::new(next_index, 1).expect("generation 1 is always non-zero")
}

// -----------------------------------------------------------------------------
// 4. Structured MCP Tool Catalog
// -----------------------------------------------------------------------------

/// Parameter schema entry for a Foreplay Canvas MCP tool.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct McpToolParam {
    pub name: String,
    pub param_type: String,
    pub required: bool,
    pub description: String,
}

/// Structured MCP tool definition exposed for local-model and agentic map building.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct CanvasMcpToolDef {
    pub name: String,
    pub category: String,
    pub description: String,
    pub requires_approval: bool,
    pub parameters: Vec<McpToolParam>,
    pub returns: String,
}

impl CanvasMcpToolDef {
    /// Emits a JSON Schema object describing this MCP tool's input parameters.
    pub fn to_json_schema(&self) -> String {
        let mut out = String::from("{\"type\":\"object\",\"properties\":{");
        for (idx, param) in self.parameters.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('"');
            json_codec::push_escaped(&mut out, &param.name);
            out.push_str("\":{\"type\":\"");
            json_codec::push_escaped(&mut out, &param.param_type);
            out.push_str("\",\"description\":\"");
            json_codec::push_escaped(&mut out, &param.description);
            out.push_str("\"}");
        }
        out.push_str("},\"required\":[");
        let mut first_req = true;
        for param in &self.parameters {
            if param.required {
                if !first_req {
                    out.push(',');
                }
                first_req = false;
                out.push('"');
                json_codec::push_escaped(&mut out, &param.name);
                out.push('"');
            }
        }
        out.push_str("]}");
        out
    }
}

/// Returns the canonical Foreplay Canvas MCP tool catalog for local-model & agentic map building.
pub fn canvas_mcp_tool_catalog() -> Vec<CanvasMcpToolDef> {
    vec![
        CanvasMcpToolDef {
            name: "canvas.create_board".into(),
            category: "workspace".into(),
            description: "Creates a new root canvas or nested subcanvas board in the active workspace.".into(),
            requires_approval: false,
            parameters: vec![
                McpToolParam {
                    name: "board_id".into(),
                    param_type: "integer".into(),
                    required: true,
                    description: "Unique board identifier.".into(),
                },
                McpToolParam {
                    name: "name".into(),
                    param_type: "string".into(),
                    required: true,
                    description: "Human-readable board title.".into(),
                },
                McpToolParam {
                    name: "parent_board_id".into(),
                    param_type: "integer".into(),
                    required: false,
                    description: "Optional parent board identifier for subcanvases.".into(),
                },
            ],
            returns: "CanvasBoardId".into(),
        },
        CanvasMcpToolDef {
            name: "canvas.add_card".into(),
            category: "graph".into(),
            description: "Adds a typed CanvasCard (Prompt, ReferenceImage, ViewportCapture, SpatialAnnotation, GeneratedAsset, PcgRule, or AgentTask).".into(),
            requires_approval: false,
            parameters: vec![
                McpToolParam {
                    name: "board_id".into(),
                    param_type: "integer".into(),
                    required: true,
                    description: "Target board identifier.".into(),
                },
                McpToolParam {
                    name: "title".into(),
                    param_type: "string".into(),
                    required: true,
                    description: "Card title.".into(),
                },
                McpToolParam {
                    name: "kind".into(),
                    param_type: "string".into(),
                    required: true,
                    description: "Card kind variant name and typed payload.".into(),
                },
                McpToolParam {
                    name: "position".into(),
                    param_type: "array".into(),
                    required: true,
                    description: "2D board coordinates [x, y].".into(),
                },
            ],
            returns: "CanvasTransaction".into(),
        },
        CanvasMcpToolDef {
            name: "canvas.connect_cards".into(),
            category: "graph".into(),
            description: "Connects two cards with a directed DAG edge, rejecting self-loops and cycles.".into(),
            requires_approval: false,
            parameters: vec![
                McpToolParam {
                    name: "board_id".into(),
                    param_type: "integer".into(),
                    required: true,
                    description: "Target board identifier.".into(),
                },
                McpToolParam {
                    name: "from_card".into(),
                    param_type: "integer".into(),
                    required: true,
                    description: "Upstream card identifier.".into(),
                },
                McpToolParam {
                    name: "from_port".into(),
                    param_type: "string".into(),
                    required: true,
                    description: "Source output port name.".into(),
                },
                McpToolParam {
                    name: "to_card".into(),
                    param_type: "integer".into(),
                    required: true,
                    description: "Downstream card identifier.".into(),
                },
                McpToolParam {
                    name: "to_port".into(),
                    param_type: "string".into(),
                    required: true,
                    description: "Destination input port name.".into(),
                },
            ],
            returns: "CanvasTransaction".into(),
        },
        CanvasMcpToolDef {
            name: "canvas.manage_deck".into(),
            category: "graph".into(),
            description: "Creates or appends cards to an ordered CanvasDeck stack for batch iterations.".into(),
            requires_approval: false,
            parameters: vec![
                McpToolParam {
                    name: "board_id".into(),
                    param_type: "integer".into(),
                    required: true,
                    description: "Target board identifier.".into(),
                },
                McpToolParam {
                    name: "deck_id".into(),
                    param_type: "integer".into(),
                    required: true,
                    description: "Deck identifier.".into(),
                },
                McpToolParam {
                    name: "card_ids".into(),
                    param_type: "array".into(),
                    required: true,
                    description: "Ordered card IDs stacked in the deck.".into(),
                },
            ],
            returns: "CanvasTransaction".into(),
        },
        CanvasMcpToolDef {
            name: "canvas.capture_viewport_pass".into(),
            category: "viewport".into(),
            description: "Captures a 3D viewport pass (Lit, Depth, Normal, or Wireframe) with a SpatialPin3D and linked SpatialAnnotation.".into(),
            requires_approval: false,
            parameters: vec![
                McpToolParam {
                    name: "board_id".into(),
                    param_type: "integer".into(),
                    required: true,
                    description: "Target board identifier.".into(),
                },
                McpToolParam {
                    name: "pass_type".into(),
                    param_type: "string".into(),
                    required: true,
                    description: "Render pass: Lit | Depth | Normal | Wireframe.".into(),
                },
                McpToolParam {
                    name: "world_position".into(),
                    param_type: "array".into(),
                    required: true,
                    description: "3D anchor coordinates [x, y, z].".into(),
                },
                McpToolParam {
                    name: "world_normal".into(),
                    param_type: "array".into(),
                    required: true,
                    description: "3D surface normal [nx, ny, nz].".into(),
                },
                McpToolParam {
                    name: "annotation_label".into(),
                    param_type: "string".into(),
                    required: true,
                    description: "Spatial annotation label or mask prompt.".into(),
                },
            ],
            returns: "CanvasTransaction".into(),
        },
        CanvasMcpToolDef {
            name: "canvas.run_local_model".into(),
            category: "local_model".into(),
            description: "Invokes a registered local ONNX sidecar hook (e.g. sam-2.1-onnx or depth-anything-3-onnx) on a source card.".into(),
            requires_approval: false,
            parameters: vec![
                McpToolParam {
                    name: "tool_id".into(),
                    param_type: "string".into(),
                    required: true,
                    description: "Toolshelf tool identifier carrying a local_model_hook.".into(),
                },
                McpToolParam {
                    name: "source_card_id".into(),
                    param_type: "integer".into(),
                    required: true,
                    description: "Input card identifier.".into(),
                },
            ],
            returns: "CanvasCardId".into(),
        },
        CanvasMcpToolDef {
            name: "canvas.place_generated_prop".into(),
            category: "scene".into(),
            description: "Places a GeneratedAsset card into IrScene coordinates via an atomic, 1-click-undoable EditorCommand batch.".into(),
            requires_approval: true,
            parameters: vec![
                McpToolParam {
                    name: "board_id".into(),
                    param_type: "integer".into(),
                    required: true,
                    description: "Target board identifier.".into(),
                },
                McpToolParam {
                    name: "card_id".into(),
                    param_type: "integer".into(),
                    required: true,
                    description: "GeneratedAsset card identifier.".into(),
                },
                McpToolParam {
                    name: "prop_name".into(),
                    param_type: "string".into(),
                    required: true,
                    description: "Spawned IrNode name.".into(),
                },
                McpToolParam {
                    name: "world_position".into(),
                    param_type: "array".into(),
                    required: true,
                    description: "World placement coordinates [x, y, z].".into(),
                },
                McpToolParam {
                    name: "world_normal".into(),
                    param_type: "array".into(),
                    required: true,
                    description: "Surface normal [nx, ny, nz].".into(),
                },
            ],
            returns: "CanvasTransaction".into(),
        },
        CanvasMcpToolDef {
            name: "canvas.undo_redo".into(),
            category: "transaction".into(),
            description: "Reverts or reapplies the most recent atomic CanvasTransaction across canvas boards and IrScene.".into(),
            requires_approval: false,
            parameters: vec![McpToolParam {
                name: "direction".into(),
                param_type: "string".into(),
                required: true,
                description: "Transaction replay direction: undo | redo.".into(),
            }],
            returns: "WorkspaceDigest".into(),
        },
        CanvasMcpToolDef {
            name: "canvas.export_workspace_json".into(),
            category: "persistence".into(),
            description: "Exports the active Foreplay Canvas workspace as canonical JSON alongside its FNV-1a digest.".into(),
            requires_approval: false,
            parameters: vec![McpToolParam {
                name: "include_digest".into(),
                param_type: "boolean".into(),
                required: false,
                description: "Whether to include the 64-bit FNV-1a workspace digest.".into(),
            }],
            returns: "JsonString".into(),
        },
    ]
}

// -----------------------------------------------------------------------------
// 5. Deterministic 64-bit FNV-1a Hasher
// -----------------------------------------------------------------------------

struct Fnv1a64 {
    state: u64,
}

impl Fnv1a64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self {
            state: Self::OFFSET_BASIS,
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state ^= u64::from(b);
            self.state = self.state.wrapping_mul(Self::PRIME);
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_f32(&mut self, v: f32) {
        let canonical = if v == 0.0 { 0.0_f32 } else { v };
        self.write_u32(canonical.to_bits());
    }

    fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }

    fn write_opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(v) => {
                self.write_u8(1);
                self.write_str(v);
            }
            None => self.write_u8(0),
        }
    }

    fn write_opt_u64(&mut self, v: Option<u64>) {
        match v {
            Some(n) => {
                self.write_u8(1);
                self.write_u64(n);
            }
            None => self.write_u8(0),
        }
    }

    fn finish(self) -> u64 {
        self.state
    }
}

// -----------------------------------------------------------------------------
// 6. Self-Contained Zero-Dep RFC 8259 JSON Codec
// -----------------------------------------------------------------------------

mod json_codec {
    use super::*;

    #[derive(Clone, Debug)]
    enum JVal {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<JVal>),
        Obj(BTreeMap<String, JVal>),
    }

    pub(super) fn push_escaped(out: &mut String, s: &str) {
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    out.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => out.push(c),
            }
        }
    }

    fn write_jval(out: &mut String, val: &JVal) {
        match val {
            JVal::Null => out.push_str("null"),
            JVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JVal::Num(n) => {
                if n.fract() == 0.0
                    && *n >= -9_007_199_254_740_991.0
                    && *n <= 9_007_199_254_740_991.0
                {
                    out.push_str(&format!("{}", *n as i64));
                } else {
                    out.push_str(&format!("{n}"));
                }
            }
            JVal::Str(s) => {
                out.push('"');
                push_escaped(out, s);
                out.push('"');
            }
            JVal::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_jval(out, item);
                }
                out.push(']');
            }
            JVal::Obj(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    push_escaped(out, k);
                    out.push_str("\":");
                    write_jval(out, v);
                }
                out.push('}');
            }
        }
    }

    fn j_u64(v: u64) -> JVal {
        JVal::Str(v.to_string())
    }

    fn j_f32_arr2(a: [f32; 2]) -> JVal {
        JVal::Arr(vec![JVal::Num(f64::from(a[0])), JVal::Num(f64::from(a[1]))])
    }

    fn j_f32_arr3(a: [f32; 3]) -> JVal {
        JVal::Arr(vec![
            JVal::Num(f64::from(a[0])),
            JVal::Num(f64::from(a[1])),
            JVal::Num(f64::from(a[2])),
        ])
    }

    fn j_node_id(nid: Option<NodeId>) -> JVal {
        match nid {
            Some(id) => {
                let mut m = BTreeMap::new();
                m.insert("index".into(), JVal::Num(f64::from(id.index)));
                m.insert(
                    "generation".into(),
                    JVal::Num(f64::from(id.generation.get())),
                );
                JVal::Obj(m)
            }
            None => JVal::Null,
        }
    }

    pub(super) fn workspace_to_json(ws: &CanvasWorkspace) -> String {
        let mut root = BTreeMap::new();
        root.insert("id".into(), JVal::Str(ws.id.clone()));
        root.insert("name".into(), JVal::Str(ws.name.clone()));
        root.insert("active_board_id".into(), j_u64(ws.active_board_id.0));
        root.insert("next_tx_id".into(), j_u64(ws.next_tx_id));

        let boards_arr: Vec<JVal> = ws
            .boards
            .values()
            .map(|b| {
                let mut bm = BTreeMap::new();
                bm.insert("id".into(), j_u64(b.id.0));
                bm.insert("name".into(), JVal::Str(b.name.clone()));
                bm.insert(
                    "parent_board_id".into(),
                    match b.parent_board_id {
                        Some(pid) => j_u64(pid.0),
                        None => JVal::Null,
                    },
                );
                bm.insert(
                    "cards".into(),
                    JVal::Arr(b.cards.values().map(card_to_jval).collect()),
                );
                bm.insert(
                    "decks".into(),
                    JVal::Arr(b.decks.values().map(deck_to_jval).collect()),
                );
                bm.insert(
                    "links".into(),
                    JVal::Arr(b.links.values().map(link_to_jval).collect()),
                );
                bm.insert(
                    "spatial_pins".into(),
                    JVal::Arr(b.spatial_pins.values().map(pin_to_jval).collect()),
                );
                JVal::Obj(bm)
            })
            .collect();
        root.insert("boards".into(), JVal::Arr(boards_arr));

        let tools_arr: Vec<JVal> = ws
            .toolshelf
            .tools
            .values()
            .map(|t| {
                let mut tm = BTreeMap::new();
                tm.insert("id".into(), JVal::Str(t.id.clone()));
                tm.insert("name".into(), JVal::Str(t.name.clone()));
                tm.insert("category".into(), JVal::Str(t.category.as_str().into()));
                tm.insert("description".into(), JVal::Str(t.description.clone()));
                tm.insert(
                    "local_model_hook".into(),
                    match &t.local_model_hook {
                        Some(h) => JVal::Str(h.clone()),
                        None => JVal::Null,
                    },
                );
                tm.insert("requires_approval".into(), JVal::Bool(t.requires_approval));
                tm.insert(
                    "input_ports".into(),
                    JVal::Arr(t.input_ports.iter().cloned().map(JVal::Str).collect()),
                );
                tm.insert(
                    "output_ports".into(),
                    JVal::Arr(t.output_ports.iter().cloned().map(JVal::Str).collect()),
                );
                JVal::Obj(tm)
            })
            .collect();
        root.insert("toolshelf".into(), JVal::Arr(tools_arr));

        let mut out = String::new();
        write_jval(&mut out, &JVal::Obj(root));
        out
    }

    fn card_to_jval(c: &CanvasCard) -> JVal {
        let mut m = BTreeMap::new();
        m.insert("id".into(), j_u64(c.id.0));
        m.insert("title".into(), JVal::Str(c.title.clone()));
        m.insert("position".into(), j_f32_arr2(c.position));
        m.insert("size".into(), j_f32_arr2(c.size));
        m.insert(
            "tags".into(),
            JVal::Arr(c.tags.iter().cloned().map(JVal::Str).collect()),
        );

        let mut prov = BTreeMap::new();
        prov.insert("author".into(), JVal::Str(c.provenance.author.clone()));
        prov.insert(
            "tool_id".into(),
            match &c.provenance.tool_id {
                Some(t) => JVal::Str(t.clone()),
                None => JVal::Null,
            },
        );
        prov.insert(
            "source_cards".into(),
            JVal::Arr(
                c.provenance
                    .source_cards
                    .iter()
                    .map(|id| j_u64(id.0))
                    .collect(),
            ),
        );
        prov.insert(
            "revision".into(),
            JVal::Num(f64::from(c.provenance.revision)),
        );
        m.insert("provenance".into(), JVal::Obj(prov));

        let mut kind = BTreeMap::new();
        match &c.kind {
            CanvasCardKind::Prompt {
                text,
                negative_prompt,
                model_hint,
            } => {
                kind.insert("type".into(), JVal::Str("Prompt".into()));
                kind.insert("text".into(), JVal::Str(text.clone()));
                kind.insert(
                    "negative_prompt".into(),
                    negative_prompt
                        .as_ref()
                        .map_or(JVal::Null, |s| JVal::Str(s.clone())),
                );
                kind.insert(
                    "model_hint".into(),
                    model_hint
                        .as_ref()
                        .map_or(JVal::Null, |s| JVal::Str(s.clone())),
                );
            }
            CanvasCardKind::ReferenceImage {
                asset_path,
                width,
                height,
                source_linked,
            } => {
                kind.insert("type".into(), JVal::Str("ReferenceImage".into()));
                kind.insert("asset_path".into(), JVal::Str(asset_path.clone()));
                kind.insert("width".into(), JVal::Num(f64::from(*width)));
                kind.insert("height".into(), JVal::Num(f64::from(*height)));
                kind.insert("source_linked".into(), JVal::Bool(*source_linked));
            }
            CanvasCardKind::ViewportCapture {
                pin_id,
                pass,
                resolution,
                capture_uri,
                linked_annotation_cards,
            } => {
                kind.insert("type".into(), JVal::Str("ViewportCapture".into()));
                kind.insert("pin_id".into(), j_u64(pin_id.0));
                kind.insert("pass".into(), JVal::Str(pass.as_str().into()));
                kind.insert(
                    "resolution".into(),
                    JVal::Arr(vec![
                        JVal::Num(f64::from(resolution[0])),
                        JVal::Num(f64::from(resolution[1])),
                    ]),
                );
                kind.insert("capture_uri".into(), JVal::Str(capture_uri.clone()));
                kind.insert(
                    "linked_annotation_cards".into(),
                    JVal::Arr(
                        linked_annotation_cards
                            .iter()
                            .map(|id| j_u64(id.0))
                            .collect(),
                    ),
                );
            }
            CanvasCardKind::SpatialAnnotation {
                pin_id,
                label,
                prompt_override,
                mask_radius_m,
                group,
            } => {
                kind.insert("type".into(), JVal::Str("SpatialAnnotation".into()));
                kind.insert("pin_id".into(), j_u64(pin_id.0));
                kind.insert("label".into(), JVal::Str(label.clone()));
                kind.insert(
                    "prompt_override".into(),
                    prompt_override
                        .as_ref()
                        .map_or(JVal::Null, |s| JVal::Str(s.clone())),
                );
                kind.insert("mask_radius_m".into(), JVal::Num(f64::from(*mask_radius_m)));
                kind.insert("group".into(), JVal::Str(group.clone()));
            }
            CanvasCardKind::GeneratedAsset {
                asset_kind,
                uri,
                seed,
                placed_node_id,
                world_position,
            } => {
                kind.insert("type".into(), JVal::Str("GeneratedAsset".into()));
                kind.insert("asset_kind".into(), JVal::Str(asset_kind.as_str().into()));
                kind.insert("uri".into(), JVal::Str(uri.clone()));
                kind.insert("seed".into(), j_u64(*seed));
                kind.insert("placed_node_id".into(), j_node_id(*placed_node_id));
                kind.insert(
                    "world_position".into(),
                    world_position.map_or(JVal::Null, j_f32_arr3),
                );
            }
            CanvasCardKind::PcgRule {
                rule_name,
                seed_path,
                density,
                parameters,
            } => {
                kind.insert("type".into(), JVal::Str("PcgRule".into()));
                kind.insert("rule_name".into(), JVal::Str(rule_name.clone()));
                kind.insert("seed_path".into(), JVal::Str(seed_path.clone()));
                kind.insert("density".into(), JVal::Num(f64::from(*density)));
                let params: BTreeMap<String, JVal> = parameters
                    .iter()
                    .map(|(k, v)| (k.clone(), JVal::Str(v.clone())))
                    .collect();
                kind.insert("parameters".into(), JVal::Obj(params));
            }
            CanvasCardKind::AgentTask {
                agent_role,
                instruction,
                status,
                requires_approval,
                approved,
            } => {
                kind.insert("type".into(), JVal::Str("AgentTask".into()));
                kind.insert("agent_role".into(), JVal::Str(agent_role.clone()));
                kind.insert("instruction".into(), JVal::Str(instruction.clone()));
                kind.insert("status".into(), JVal::Str(status.as_str().into()));
                kind.insert("requires_approval".into(), JVal::Bool(*requires_approval));
                kind.insert("approved".into(), JVal::Bool(*approved));
            }
            CanvasCardKind::ArborGenome {
                species_id,
                seed,
                genome_uri,
                crown_shyness,
                apical_dominance,
                phototropism,
                max_age_years,
                parameters,
            } => {
                kind.insert("type".into(), JVal::Str("ArborGenome".into()));
                kind.insert("species_id".into(), JVal::Str(species_id.clone()));
                kind.insert("seed".into(), j_u64(*seed));
                kind.insert("genome_uri".into(), JVal::Str(genome_uri.clone()));
                kind.insert("crown_shyness".into(), JVal::Num(f64::from(*crown_shyness)));
                kind.insert(
                    "apical_dominance".into(),
                    JVal::Num(f64::from(*apical_dominance)),
                );
                kind.insert("phototropism".into(), JVal::Num(f64::from(*phototropism)));
                kind.insert("max_age_years".into(), JVal::Num(f64::from(*max_age_years)));
                let params: BTreeMap<String, JVal> = parameters
                    .iter()
                    .map(|(k, v)| (k.clone(), JVal::Str(v.clone())))
                    .collect();
                kind.insert("parameters".into(), JVal::Obj(params));
            }
            CanvasCardKind::StandBiomeGraph {
                biome_id,
                sector_bounds_min,
                sector_bounds_max,
                density_per_ha,
                canopy_layers,
                soil_moisture,
                slope_limit_deg,
            } => {
                kind.insert("type".into(), JVal::Str("StandBiomeGraph".into()));
                kind.insert("biome_id".into(), JVal::Str(biome_id.clone()));
                kind.insert("sector_bounds_min".into(), j_f32_arr3(*sector_bounds_min));
                kind.insert("sector_bounds_max".into(), j_f32_arr3(*sector_bounds_max));
                kind.insert(
                    "density_per_ha".into(),
                    JVal::Num(f64::from(*density_per_ha)),
                );
                kind.insert("canopy_layers".into(), JVal::Num(f64::from(*canopy_layers)));
                kind.insert("soil_moisture".into(), JVal::Num(f64::from(*soil_moisture)));
                kind.insert(
                    "slope_limit_deg".into(),
                    JVal::Num(f64::from(*slope_limit_deg)),
                );
            }
            CanvasCardKind::NiagaraModuleGraph {
                emitter_name,
                module_stage,
                wind_velocity,
                turbulence_strength,
                grid_resolution,
                bytecode_hash,
            } => {
                kind.insert("type".into(), JVal::Str("NiagaraModuleGraph".into()));
                kind.insert("emitter_name".into(), JVal::Str(emitter_name.clone()));
                kind.insert("module_stage".into(), JVal::Str(module_stage.clone()));
                kind.insert("wind_velocity".into(), j_f32_arr3(*wind_velocity));
                kind.insert(
                    "turbulence_strength".into(),
                    JVal::Num(f64::from(*turbulence_strength)),
                );
                kind.insert(
                    "grid_resolution".into(),
                    JVal::Arr(vec![
                        JVal::Num(f64::from(grid_resolution[0])),
                        JVal::Num(f64::from(grid_resolution[1])),
                        JVal::Num(f64::from(grid_resolution[2])),
                    ]),
                );
                kind.insert("bytecode_hash".into(), j_u64(*bytecode_hash));
            }
            CanvasCardKind::GenesisEpochTimeline {
                epoch_label,
                epoch_years,
                climate_moisture,
                fire_disturbance_rate,
                pinned,
                target_stand_node,
            } => {
                kind.insert("type".into(), JVal::Str("GenesisEpochTimeline".into()));
                kind.insert("epoch_label".into(), JVal::Str(epoch_label.clone()));
                kind.insert("epoch_years".into(), JVal::Num(f64::from(*epoch_years)));
                kind.insert(
                    "climate_moisture".into(),
                    JVal::Num(f64::from(*climate_moisture)),
                );
                kind.insert(
                    "fire_disturbance_rate".into(),
                    JVal::Num(f64::from(*fire_disturbance_rate)),
                );
                kind.insert("pinned".into(), JVal::Bool(*pinned));
                kind.insert("target_stand_node".into(), j_node_id(*target_stand_node));
            }
            CanvasCardKind::PhotoToDnaExtract {
                source_image_card,
                sam_mask_model,
                depth_model,
                extracted_species,
                confidence,
                recipe_uri,
            } => {
                kind.insert("type".into(), JVal::Str("PhotoToDnaExtract".into()));
                kind.insert(
                    "source_image_card".into(),
                    match source_image_card {
                        Some(cid) => j_u64(cid.0),
                        None => JVal::Null,
                    },
                );
                kind.insert("sam_mask_model".into(), JVal::Str(sam_mask_model.clone()));
                kind.insert("depth_model".into(), JVal::Str(depth_model.clone()));
                kind.insert(
                    "extracted_species".into(),
                    JVal::Str(extracted_species.clone()),
                );
                kind.insert("confidence".into(), JVal::Num(f64::from(*confidence)));
                kind.insert("recipe_uri".into(), JVal::Str(recipe_uri.clone()));
            }
        }
        m.insert("kind".into(), JVal::Obj(kind));
        JVal::Obj(m)
    }

    fn deck_to_jval(d: &CanvasDeck) -> JVal {
        let mut m = BTreeMap::new();
        m.insert("id".into(), j_u64(d.id.0));
        m.insert("name".into(), JVal::Str(d.name.clone()));
        m.insert(
            "card_ids".into(),
            JVal::Arr(d.card_ids.iter().map(|id| j_u64(id.0)).collect()),
        );
        m.insert("active_index".into(), JVal::Num(d.active_index as f64));
        m.insert("position".into(), j_f32_arr2(d.position));
        JVal::Obj(m)
    }

    fn link_to_jval(l: &CanvasLink) -> JVal {
        let mut m = BTreeMap::new();
        m.insert("id".into(), j_u64(l.id.0));
        m.insert("from_card".into(), j_u64(l.from_card.0));
        m.insert("from_port".into(), JVal::Str(l.from_port.clone()));
        m.insert("to_card".into(), j_u64(l.to_card.0));
        m.insert("to_port".into(), JVal::Str(l.to_port.clone()));
        m.insert("label".into(), JVal::Str(l.label.clone()));
        JVal::Obj(m)
    }

    fn pin_to_jval(p: &SpatialPin3D) -> JVal {
        let mut m = BTreeMap::new();
        m.insert("id".into(), j_u64(p.id.0));
        m.insert("label".into(), JVal::Str(p.label.clone()));
        m.insert("world_position".into(), j_f32_arr3(p.world_position));
        m.insert("world_normal".into(), j_f32_arr3(p.world_normal));
        let mut cam = BTreeMap::new();
        cam.insert("position".into(), j_f32_arr3(p.camera_pose.position));
        cam.insert("forward".into(), j_f32_arr3(p.camera_pose.forward));
        cam.insert("up".into(), j_f32_arr3(p.camera_pose.up));
        cam.insert(
            "fov_deg".into(),
            JVal::Num(f64::from(p.camera_pose.fov_deg)),
        );
        m.insert("camera_pose".into(), JVal::Obj(cam));
        m.insert("pass_type".into(), JVal::Str(p.pass_type.as_str().into()));
        m.insert("target_node_id".into(), j_node_id(p.target_node_id));
        JVal::Obj(m)
    }

    // --- Typed zero-DOM serde_json parser (RFC 8259 + depth cap + UTF-16 surrogates) ---

    use serde::de::{self, Deserializer, Visitor};
    use std::fmt;

    fn parse_u64_num_str(v: &str) -> Result<u64, String> {
        if let Ok(u) = v.parse::<u64>() {
            return Ok(u);
        }
        let f: f64 = v.parse().map_err(|_| format!("invalid u64 number '{v}'"))?;
        if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f < 18_446_744_073_709_551_616.0 {
            Ok(f as u64)
        } else {
            Err(format!("expected non-negative u64, got '{v}'"))
        }
    }

    #[derive(Copy, Clone)]
    struct WireU64(u64);

    impl<'de> Deserialize<'de> for WireU64 {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct U64Visitor;
            impl<'de> Visitor<'de> for U64Visitor {
                type Value = WireU64;

                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str("a u64 integer or decimal string")
                }

                fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                    Ok(WireU64(v))
                }

                fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                    u64::try_from(v).map(WireU64).map_err(E::custom)
                }

                fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                    if v.is_finite()
                        && v >= 0.0
                        && v.fract() == 0.0
                        && v < 18_446_744_073_709_551_616.0
                    {
                        Ok(WireU64(v as u64))
                    } else {
                        Err(E::custom("expected non-negative u64"))
                    }
                }

                fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                    v.parse::<u64>().map(WireU64).map_err(E::custom)
                }

                fn visit_map<A: de::MapAccess<'de>>(
                    self,
                    mut map: A,
                ) -> Result<Self::Value, A::Error> {
                    // Handle serde_json arbitrary_precision internal number map representation.
                    let Some((k, v)) = map.next_entry::<String, String>()? else {
                        return Err(de::Error::custom("expected u64 string or number"));
                    };
                    if k == "$serde_json::private::Number" && map.next_key::<String>()?.is_none() {
                        parse_u64_num_str(&v)
                            .map(WireU64)
                            .map_err(de::Error::custom)
                    } else {
                        Err(de::Error::custom("expected u64 string or number"))
                    }
                }
            }
            deserializer.deserialize_any(U64Visitor)
        }
    }

    #[derive(Deserialize)]
    struct WireNodeId {
        index: u32,
        generation: u32,
    }

    impl WireNodeId {
        fn into_node_id(self) -> Result<NodeId, CanvasError> {
            NodeId::new(self.index, self.generation).ok_or_else(|| {
                CanvasError::JsonParseError("NodeId generation must be non-zero".into())
            })
        }
    }

    #[derive(Deserialize)]
    struct WireProvenance {
        author: String,
        tool_id: Option<String>,
        source_cards: Vec<WireU64>,
        revision: u32,
    }

    // Flat struct avoids serde internally-tagged `Content` buffering (which breaks under
    // serde_json's `arbitrary_precision` feature and allocates an intermediate AST).
    #[derive(Deserialize)]
    struct WireCardKind {
        #[serde(rename = "type")]
        kind_type: String,
        text: Option<String>,
        negative_prompt: Option<String>,
        model_hint: Option<String>,
        asset_path: Option<String>,
        width: Option<u32>,
        height: Option<u32>,
        source_linked: Option<bool>,
        pin_id: Option<WireU64>,
        pass: Option<String>,
        resolution: Option<[u32; 2]>,
        capture_uri: Option<String>,
        linked_annotation_cards: Option<Vec<WireU64>>,
        label: Option<String>,
        prompt_override: Option<String>,
        mask_radius_m: Option<f32>,
        group: Option<String>,
        asset_kind: Option<String>,
        uri: Option<String>,
        seed: Option<WireU64>,
        placed_node_id: Option<WireNodeId>,
        world_position: Option<[f32; 3]>,
        rule_name: Option<String>,
        seed_path: Option<String>,
        density: Option<f32>,
        parameters: Option<BTreeMap<String, String>>,
        agent_role: Option<String>,
        instruction: Option<String>,
        status: Option<String>,
        requires_approval: Option<bool>,
        approved: Option<bool>,
        species_id: Option<String>,
        genome_uri: Option<String>,
        crown_shyness: Option<f32>,
        apical_dominance: Option<f32>,
        phototropism: Option<f32>,
        max_age_years: Option<f32>,
        biome_id: Option<String>,
        sector_bounds_min: Option<[f32; 3]>,
        sector_bounds_max: Option<[f32; 3]>,
        density_per_ha: Option<f32>,
        canopy_layers: Option<u32>,
        soil_moisture: Option<f32>,
        slope_limit_deg: Option<f32>,
        emitter_name: Option<String>,
        module_stage: Option<String>,
        wind_velocity: Option<[f32; 3]>,
        turbulence_strength: Option<f32>,
        grid_resolution: Option<[u32; 3]>,
        bytecode_hash: Option<WireU64>,
        epoch_label: Option<String>,
        epoch_years: Option<f32>,
        climate_moisture: Option<f32>,
        fire_disturbance_rate: Option<f32>,
        pinned: Option<bool>,
        target_stand_node: Option<WireNodeId>,
        source_image_card: Option<WireU64>,
        sam_mask_model: Option<String>,
        depth_model: Option<String>,
        extracted_species: Option<String>,
        confidence: Option<f32>,
        recipe_uri: Option<String>,
    }

    impl WireCardKind {
        fn into_kind(self) -> Result<CanvasCardKind, CanvasError> {
            fn req_field<T>(v: Option<T>, k: &str) -> Result<T, CanvasError> {
                v.ok_or_else(|| CanvasError::JsonParseError(format!("missing key '{k}'")))
            }
            match self.kind_type.as_str() {
                "Prompt" => Ok(CanvasCardKind::Prompt {
                    text: req_field(self.text, "text")?,
                    negative_prompt: self.negative_prompt,
                    model_hint: self.model_hint,
                }),
                "ReferenceImage" => Ok(CanvasCardKind::ReferenceImage {
                    asset_path: req_field(self.asset_path, "asset_path")?,
                    width: req_field(self.width, "width")?,
                    height: req_field(self.height, "height")?,
                    source_linked: req_field(self.source_linked, "source_linked")?,
                }),
                "ViewportCapture" => Ok(CanvasCardKind::ViewportCapture {
                    pin_id: SpatialPinId(req_field(self.pin_id, "pin_id")?.0),
                    pass: ViewportPassKind::from_str_name(&req_field(self.pass, "pass")?)?,
                    resolution: req_field(self.resolution, "resolution")?,
                    capture_uri: req_field(self.capture_uri, "capture_uri")?,
                    linked_annotation_cards: req_field(
                        self.linked_annotation_cards,
                        "linked_annotation_cards",
                    )?
                    .into_iter()
                    .map(|c| CanvasCardId(c.0))
                    .collect(),
                }),
                "SpatialAnnotation" => Ok(CanvasCardKind::SpatialAnnotation {
                    pin_id: SpatialPinId(req_field(self.pin_id, "pin_id")?.0),
                    label: req_field(self.label, "label")?,
                    prompt_override: self.prompt_override,
                    mask_radius_m: req_field(self.mask_radius_m, "mask_radius_m")?,
                    group: req_field(self.group, "group")?,
                }),
                "GeneratedAsset" => Ok(CanvasCardKind::GeneratedAsset {
                    asset_kind: GeneratedAssetKind::from_str_name(&req_field(
                        self.asset_kind,
                        "asset_kind",
                    )?)?,
                    uri: req_field(self.uri, "uri")?,
                    seed: req_field(self.seed, "seed")?.0,
                    placed_node_id: self
                        .placed_node_id
                        .map(WireNodeId::into_node_id)
                        .transpose()?,
                    world_position: self.world_position,
                }),
                "PcgRule" => Ok(CanvasCardKind::PcgRule {
                    rule_name: req_field(self.rule_name, "rule_name")?,
                    seed_path: req_field(self.seed_path, "seed_path")?,
                    density: req_field(self.density, "density")?,
                    parameters: req_field(self.parameters, "parameters")?,
                }),
                "AgentTask" => Ok(CanvasCardKind::AgentTask {
                    agent_role: req_field(self.agent_role, "agent_role")?,
                    instruction: req_field(self.instruction, "instruction")?,
                    status: AgentTaskStatus::from_str_name(&req_field(self.status, "status")?)?,
                    requires_approval: req_field(self.requires_approval, "requires_approval")?,
                    approved: req_field(self.approved, "approved")?,
                }),
                "ArborGenome" => Ok(CanvasCardKind::ArborGenome {
                    species_id: req_field(self.species_id, "species_id")?,
                    seed: req_field(self.seed, "seed")?.0,
                    genome_uri: req_field(self.genome_uri, "genome_uri")?,
                    crown_shyness: req_field(self.crown_shyness, "crown_shyness")?,
                    apical_dominance: req_field(self.apical_dominance, "apical_dominance")?,
                    phototropism: req_field(self.phototropism, "phototropism")?,
                    max_age_years: req_field(self.max_age_years, "max_age_years")?,
                    parameters: req_field(self.parameters, "parameters")?,
                }),
                "StandBiomeGraph" => Ok(CanvasCardKind::StandBiomeGraph {
                    biome_id: req_field(self.biome_id, "biome_id")?,
                    sector_bounds_min: req_field(self.sector_bounds_min, "sector_bounds_min")?,
                    sector_bounds_max: req_field(self.sector_bounds_max, "sector_bounds_max")?,
                    density_per_ha: req_field(self.density_per_ha, "density_per_ha")?,
                    canopy_layers: req_field(self.canopy_layers, "canopy_layers")?,
                    soil_moisture: req_field(self.soil_moisture, "soil_moisture")?,
                    slope_limit_deg: req_field(self.slope_limit_deg, "slope_limit_deg")?,
                }),
                "NiagaraModuleGraph" => Ok(CanvasCardKind::NiagaraModuleGraph {
                    emitter_name: req_field(self.emitter_name, "emitter_name")?,
                    module_stage: req_field(self.module_stage, "module_stage")?,
                    wind_velocity: req_field(self.wind_velocity, "wind_velocity")?,
                    turbulence_strength: req_field(
                        self.turbulence_strength,
                        "turbulence_strength",
                    )?,
                    grid_resolution: req_field(self.grid_resolution, "grid_resolution")?,
                    bytecode_hash: req_field(self.bytecode_hash, "bytecode_hash")?.0,
                }),
                "GenesisEpochTimeline" => Ok(CanvasCardKind::GenesisEpochTimeline {
                    epoch_label: req_field(self.epoch_label, "epoch_label")?,
                    epoch_years: req_field(self.epoch_years, "epoch_years")?,
                    climate_moisture: req_field(self.climate_moisture, "climate_moisture")?,
                    fire_disturbance_rate: req_field(
                        self.fire_disturbance_rate,
                        "fire_disturbance_rate",
                    )?,
                    pinned: req_field(self.pinned, "pinned")?,
                    target_stand_node: self
                        .target_stand_node
                        .map(WireNodeId::into_node_id)
                        .transpose()?,
                }),
                "PhotoToDnaExtract" => Ok(CanvasCardKind::PhotoToDnaExtract {
                    source_image_card: self.source_image_card.map(|c| CanvasCardId(c.0)),
                    sam_mask_model: req_field(self.sam_mask_model, "sam_mask_model")?,
                    depth_model: req_field(self.depth_model, "depth_model")?,
                    extracted_species: req_field(self.extracted_species, "extracted_species")?,
                    confidence: req_field(self.confidence, "confidence")?,
                    recipe_uri: req_field(self.recipe_uri, "recipe_uri")?,
                }),
                other => Err(CanvasError::JsonParseError(format!(
                    "unknown CanvasCardKind: {other}"
                ))),
            }
        }
    }

    #[derive(Deserialize)]
    struct WireCard {
        id: WireU64,
        title: String,
        position: [f32; 2],
        size: [f32; 2],
        tags: Vec<String>,
        provenance: WireProvenance,
        kind: WireCardKind,
    }

    #[derive(Deserialize)]
    struct WireDeck {
        id: WireU64,
        name: String,
        card_ids: Vec<WireU64>,
        active_index: u32,
        position: [f32; 2],
    }

    #[derive(Deserialize)]
    struct WireLink {
        id: WireU64,
        from_card: WireU64,
        from_port: String,
        to_card: WireU64,
        to_port: String,
        label: String,
    }

    #[derive(Deserialize)]
    struct WirePin {
        id: WireU64,
        label: String,
        world_position: [f32; 3],
        world_normal: [f32; 3],
        camera_pose: CameraPose3D,
        pass_type: String,
        target_node_id: Option<WireNodeId>,
    }

    #[derive(Deserialize)]
    struct WireBoard {
        id: WireU64,
        name: String,
        parent_board_id: Option<WireU64>,
        spatial_pins: Vec<WirePin>,
        cards: Vec<WireCard>,
        decks: Vec<WireDeck>,
        links: Vec<WireLink>,
    }

    #[derive(Deserialize)]
    struct WireTool {
        id: String,
        name: String,
        category: String,
        description: String,
        local_model_hook: Option<String>,
        requires_approval: bool,
        input_ports: Vec<String>,
        output_ports: Vec<String>,
    }

    #[derive(Deserialize)]
    struct WireWorkspace {
        id: String,
        name: String,
        active_board_id: WireU64,
        next_tx_id: WireU64,
        boards: Vec<WireBoard>,
        toolshelf: Vec<WireTool>,
    }

    pub(super) fn workspace_from_json(input: &str) -> Result<CanvasWorkspace, CanvasError> {
        let wire: WireWorkspace = serde_json::from_str(input)
            .map_err(|e| CanvasError::JsonParseError(e.to_string()))?;

        let active_board_id = CanvasBoardId(wire.active_board_id.0);
        let mut boards = BTreeMap::new();
        for wb in wire.boards {
            let board_id = CanvasBoardId(wb.id.0);
            let mut board = CanvasBoard::new(
                board_id,
                wb.name,
                wb.parent_board_id.map(|p| CanvasBoardId(p.0)),
            );

            for wp in wb.spatial_pins {
                let pin = SpatialPin3D {
                    id: SpatialPinId(wp.id.0),
                    label: wp.label,
                    world_position: wp.world_position,
                    world_normal: wp.world_normal,
                    camera_pose: wp.camera_pose,
                    pass_type: ViewportPassKind::from_str_name(&wp.pass_type)?,
                    target_node_id: wp
                        .target_node_id
                        .map(WireNodeId::into_node_id)
                        .transpose()?,
                };
                board.spatial_pins.insert(pin.id, pin);
            }

            for wc in wb.cards {
                let card = CanvasCard {
                    id: CanvasCardId(wc.id.0),
                    title: wc.title,
                    position: wc.position,
                    size: wc.size,
                    kind: wc.kind.into_kind()?,
                    tags: wc.tags,
                    provenance: CardProvenance {
                        author: wc.provenance.author,
                        tool_id: wc.provenance.tool_id,
                        source_cards: wc
                            .provenance
                            .source_cards
                            .into_iter()
                            .map(|c| CanvasCardId(c.0))
                            .collect(),
                        revision: wc.provenance.revision,
                    },
                };
                board.cards.insert(card.id, card);
            }

            for wd in wb.decks {
                let deck = CanvasDeck {
                    id: CanvasDeckId(wd.id.0),
                    name: wd.name,
                    card_ids: wd
                        .card_ids
                        .into_iter()
                        .map(|c| CanvasCardId(c.0))
                        .collect(),
                    active_index: wd.active_index as usize,
                    position: wd.position,
                };
                board.decks.insert(deck.id, deck);
            }

            for wl in wb.links {
                board.add_link(CanvasLink {
                    id: CanvasLinkId(wl.id.0),
                    from_card: CanvasCardId(wl.from_card.0),
                    from_port: wl.from_port,
                    to_card: CanvasCardId(wl.to_card.0),
                    to_port: wl.to_port,
                    label: wl.label,
                })?;
            }

            boards.insert(board_id, board);
        }

        if !boards.contains_key(&active_board_id) {
            return Err(CanvasError::BoardNotFound(active_board_id));
        }

        let mut tools = BTreeMap::new();
        for wt in wire.toolshelf {
            let tool = CanvasToolSpec {
                id: wt.id,
                name: wt.name,
                category: CanvasToolCategory::from_str_name(&wt.category)?,
                description: wt.description,
                local_model_hook: wt.local_model_hook,
                requires_approval: wt.requires_approval,
                input_ports: wt.input_ports,
                output_ports: wt.output_ports,
            };
            tools.insert(tool.id.clone(), tool);
        }

        Ok(CanvasWorkspace {
            id: wire.id,
            name: wire.name,
            active_board_id,
            boards,
            toolshelf: CanvasToolshelf { tools },
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            next_tx_id: wire.next_tx_id.0,
        })
    }
}

// -----------------------------------------------------------------------------
// 7. Unit Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_prompt_card(id: u64, title: &str, pos: [f32; 2]) -> CanvasCard {
        CanvasCard::new(
            CanvasCardId(id),
            title,
            pos,
            CanvasCardKind::Prompt {
                text: format!("Prompt for {title}"),
                negative_prompt: Some("low-poly artifacts".into()),
                model_hint: Some("local-sdxl".into()),
            },
        )
    }

    fn sample_pin(id: u64, pass: ViewportPassKind) -> SpatialPin3D {
        SpatialPin3D {
            id: SpatialPinId(id),
            label: format!("Pin_{id}"),
            world_position: [12.5, 1.0, -4.25],
            world_normal: [0.0, 1.0, 0.0],
            camera_pose: CameraPose3D {
                position: [12.5, 4.0, 2.0],
                forward: [0.0, -0.4, -0.9],
                up: [0.0, 1.0, 0.0],
                fov_deg: 55.0,
            },
            pass_type: pass,
            target_node_id: None,
        }
    }

    #[test]
    fn dag_cycle_detection_rejects_self_loop_and_multi_hop_cycles() {
        let mut board = CanvasBoard::new(CanvasBoardId(1), "DAG Test", None);
        board
            .cards
            .insert(CanvasCardId(1), sample_prompt_card(1, "A", [0.0, 0.0]));
        board
            .cards
            .insert(CanvasCardId(2), sample_prompt_card(2, "B", [100.0, 0.0]));
        board
            .cards
            .insert(CanvasCardId(3), sample_prompt_card(3, "C", [200.0, 0.0]));

        // Self-loop rejected.
        let self_loop = CanvasLink {
            id: CanvasLinkId(10),
            from_card: CanvasCardId(1),
            from_port: "out".into(),
            to_card: CanvasCardId(1),
            to_port: "in".into(),
            label: "self".into(),
        };
        assert_eq!(
            board.add_link(self_loop),
            Err(CanvasError::CycleDetected {
                from: CanvasCardId(1),
                to: CanvasCardId(1),
            })
        );

        // Valid chain: 1 -> 2 -> 3.
        board
            .add_link(CanvasLink {
                id: CanvasLinkId(1),
                from_card: CanvasCardId(1),
                from_port: "out".into(),
                to_card: CanvasCardId(2),
                to_port: "in".into(),
                label: "1->2".into(),
            })
            .expect("1->2 valid");
        board
            .add_link(CanvasLink {
                id: CanvasLinkId(2),
                from_card: CanvasCardId(2),
                from_port: "out".into(),
                to_card: CanvasCardId(3),
                to_port: "in".into(),
                label: "2->3".into(),
            })
            .expect("2->3 valid");

        // Multi-hop back-edge 3 -> 1 rejected.
        let cycle = CanvasLink {
            id: CanvasLinkId(3),
            from_card: CanvasCardId(3),
            from_port: "out".into(),
            to_card: CanvasCardId(1),
            to_port: "in".into(),
            label: "3->1".into(),
        };
        assert_eq!(
            board.add_link(cycle),
            Err(CanvasError::CycleDetected {
                from: CanvasCardId(3),
                to: CanvasCardId(1),
            })
        );

        assert_eq!(
            board.topological_order().expect("DAG topo sort"),
            vec![CanvasCardId(1), CanvasCardId(2), CanvasCardId(3)]
        );
    }

    #[test]
    fn card_deck_spatial_pin_crud_and_undo_redo_bit_exactness() {
        let mut ws = CanvasWorkspace::new("ws_crud", "Fernbank Alley");
        let root = ws.active_board_id;
        let digest_initial = ws.digest();

        // Tx 1: Add two cards, a deck, a spatial pin, and a link.
        let tx1 = ws
            .plan_transaction(
                "Create initial blockout cards",
                &[
                    CanvasAgentAction::AddCard {
                        board_id: root,
                        card: sample_prompt_card(1, "Alley Concept", [0.0, 0.0]),
                    },
                    CanvasAgentAction::AddCard {
                        board_id: root,
                        card: sample_prompt_card(2, "Neon Sign Variant", [320.0, 0.0]),
                    },
                    CanvasAgentAction::CreateDeck {
                        board_id: root,
                        deck: CanvasDeck::new(CanvasDeckId(1), "Sign Iterations", [640.0, 0.0]),
                    },
                    CanvasAgentAction::AddCardToDeck {
                        board_id: root,
                        deck_id: CanvasDeckId(1),
                        card_id: CanvasCardId(2),
                    },
                    CanvasAgentAction::AddSpatialPin {
                        board_id: root,
                        pin: sample_pin(1, ViewportPassKind::Depth),
                    },
                    CanvasAgentAction::ConnectCards {
                        board_id: root,
                        link: CanvasLink {
                            id: CanvasLinkId(1),
                            from_card: CanvasCardId(1),
                            from_port: "prompt".into(),
                            to_card: CanvasCardId(2),
                            to_port: "prompt".into(),
                            label: "refines".into(),
                        },
                    },
                ],
                None,
            )
            .expect("plan tx1");
        ws.commit_transaction(tx1, None).expect("commit tx1");
        let digest_after_tx1 = ws.digest();
        assert_ne!(digest_initial, digest_after_tx1);
        assert_eq!(ws.board(root).unwrap().cards.len(), 2);
        assert_eq!(
            ws.board(root).unwrap().decks[&CanvasDeckId(1)].active_card(),
            Some(CanvasCardId(2))
        );

        // Tx 2: Move card 1 and delete card 2 (cascading deck/link cleanup).
        let tx2 = ws
            .plan_transaction(
                "Move concept and prune variant",
                &[
                    CanvasAgentAction::MoveCard {
                        board_id: root,
                        card_id: CanvasCardId(1),
                        new_position: [48.0, 96.0],
                    },
                    CanvasAgentAction::DeleteCard {
                        board_id: root,
                        card_id: CanvasCardId(2),
                    },
                ],
                None,
            )
            .expect("plan tx2");
        ws.commit_transaction(tx2, None).expect("commit tx2");
        let digest_after_tx2 = ws.digest();
        assert_eq!(ws.board(root).unwrap().cards.len(), 1);
        assert!(ws.board(root).unwrap().links.is_empty());
        assert!(
            ws.board(root).unwrap().decks[&CanvasDeckId(1)]
                .card_ids
                .is_empty()
        );

        // Undo tx2 -> bit-exact match with digest_after_tx1.
        ws.undo(None).expect("undo tx2");
        assert_eq!(ws.digest(), digest_after_tx1);
        assert_eq!(ws.board(root).unwrap().cards.len(), 2);
        assert_eq!(ws.board(root).unwrap().links.len(), 1);

        // Undo tx1 -> bit-exact match with digest_initial.
        ws.undo(None).expect("undo tx1");
        assert_eq!(ws.digest(), digest_initial);
        assert!(ws.board(root).unwrap().cards.is_empty());
        assert!(ws.board(root).unwrap().spatial_pins.is_empty());

        // Redo tx1 & tx2 -> bit-exact match with digest_after_tx2.
        ws.redo(None).expect("redo tx1");
        assert_eq!(ws.digest(), digest_after_tx1);
        ws.redo(None).expect("redo tx2");
        assert_eq!(ws.digest(), digest_after_tx2);
    }

    #[test]
    fn viewport_capture_and_spatial_annotation_linking() {
        let mut ws = CanvasWorkspace::new("ws_vp", "Viewport Capture");
        let root = ws.active_board_id;
        let before = ws.digest();

        let tx = ws
            .plan_transaction(
                "Capture normal pass with awning annotation",
                &[CanvasAgentAction::CaptureViewportWithAnnotation {
                    board_id: root,
                    pin: sample_pin(42, ViewportPassKind::Normal),
                    capture_card_id: CanvasCardId(100),
                    annotation_card_id: CanvasCardId(101),
                    link_id: CanvasLinkId(200),
                    capture_title: "Diner Facade Normal Pass".into(),
                    capture_uri: "canvas://captures/diner_normal_01.png".into(),
                    resolution: [1920, 1080],
                    annotation_label: "Replace broken neon awning".into(),
                    prompt_override: Some("retro cyan neon diner awning in rain".into()),
                    mask_radius_m: 2.25,
                    group: "exterior_props".into(),
                }],
                None,
            )
            .expect("plan capture+annotation");
        ws.commit_transaction(tx, None)
            .expect("commit capture+annotation");

        let board = ws.board(root).unwrap();
        assert_eq!(board.spatial_pins.len(), 1);
        assert_eq!(board.links.len(), 1);

        match &board.cards[&CanvasCardId(100)].kind {
            CanvasCardKind::ViewportCapture {
                pin_id,
                pass,
                linked_annotation_cards,
                ..
            } => {
                assert_eq!(*pin_id, SpatialPinId(42));
                assert_eq!(*pass, ViewportPassKind::Normal);
                assert_eq!(linked_annotation_cards, &vec![CanvasCardId(101)]);
            }
            other => panic!("expected ViewportCapture, got {other:?}"),
        }

        match &board.cards[&CanvasCardId(101)].kind {
            CanvasCardKind::SpatialAnnotation {
                pin_id,
                mask_radius_m,
                group,
                ..
            } => {
                assert_eq!(*pin_id, SpatialPinId(42));
                assert!((*mask_radius_m - 2.25).abs() < 1e-6);
                assert_eq!(group, "exterior_props");
            }
            other => panic!("expected SpatialAnnotation, got {other:?}"),
        }

        // Single undo cleanly removes pin, capture card, annotation card, and link.
        ws.undo(None).expect("undo capture");
        assert_eq!(ws.digest(), before);
    }

    #[test]
    fn place_generated_prop_in_ir_scene_with_atomic_undo_redo() {
        let mut ws = CanvasWorkspace::new("ws_scene", "Prop Placement");
        let root = ws.active_board_id;
        let mut scene = IrScene::new("ShowcaseDistrict");

        let gen_card = CanvasCard::new(
            CanvasCardId(7),
            "Generated Rain Lamp",
            [120.0, 40.0],
            CanvasCardKind::GeneratedAsset {
                asset_kind: GeneratedAssetKind::Mesh,
                uri: "assets/generated/rain_lamp_07.glb".into(),
                seed: 987_654_321,
                placed_node_id: None,
                world_position: None,
            },
        );
        let add_tx = ws
            .plan_transaction(
                "Add generated mesh card",
                &[CanvasAgentAction::AddCard {
                    board_id: root,
                    card: gen_card,
                }],
                Some(&scene),
            )
            .expect("plan add card");
        ws.commit_transaction(add_tx, Some(&mut scene))
            .expect("commit add card");

        let ws_digest_before_place = ws.digest();
        let scene_before_place = scene.clone();

        let place_tx = ws
            .plan_transaction(
                "Place generated rain lamp into ShowcaseDistrict",
                &[CanvasAgentAction::PlaceGeneratedPropInScene {
                    board_id: root,
                    card_id: CanvasCardId(7),
                    prop_name: "RainLamp_01".into(),
                    class_name: "MeshInstance3D".into(),
                    world_position: [8.0, 0.0, -3.5],
                    world_normal: [0.0, 1.0, 0.0],
                    parent: None,
                    asset_uri: "assets/generated/rain_lamp_07.glb".into(),
                }],
                Some(&scene),
            )
            .expect("plan placement");
        assert!(place_tx.as_editor_batch().is_some());
        ws.commit_transaction(place_tx, Some(&mut scene))
            .expect("commit placement");

        assert_eq!(scene.nodes.len(), 1);
        let spawned_node = scene.nodes.values().next().unwrap();
        assert_eq!(spawned_node.name, "RainLamp_01");
        assert_eq!(
            spawned_node.properties.get("position"),
            Some(&IrValue::Vec3([8.0, 0.0, -3.5]))
        );

        let ws_digest_after_place = ws.digest();
        let scene_after_place = scene.clone();

        // 1-click Undo restores both CanvasWorkspace and IrScene bit-exactly.
        ws.undo(Some(&mut scene)).expect("undo placement");
        assert_eq!(ws.digest(), ws_digest_before_place);
        assert_eq!(scene, scene_before_place);

        // Redo reapplies both bit-exactly.
        ws.redo(Some(&mut scene)).expect("redo placement");
        assert_eq!(ws.digest(), ws_digest_after_place);
        assert_eq!(scene, scene_after_place);
    }

    #[test]
    fn workspace_json_save_load_round_trip() {
        let mut ws = CanvasWorkspace::new("ws_json", "Roundtrip \"Studio\" \\ Canvas");
        let root = ws.active_board_id;
        ws.create_board(CanvasBoardId(2), "Subcanvas: Interiors", Some(root))
            .expect("create subcanvas");

        let mut pcg_params = BTreeMap::new();
        pcg_params.insert("min_spacing_m".into(), "3.5".into());
        pcg_params.insert("biome".into(), "twilight_rain".into());

        let actions = vec![
            CanvasAgentAction::AddSpatialPin {
                board_id: root,
                pin: sample_pin(1, ViewportPassKind::Wireframe),
            },
            CanvasAgentAction::AddCard {
                board_id: root,
                card: sample_prompt_card(1, "Mood Prompt\nLine 2", [10.5, 20.25]),
            },
            CanvasAgentAction::AddCard {
                board_id: root,
                card: CanvasCard::new(
                    CanvasCardId(2),
                    "Ref Photo",
                    [100.0, 20.0],
                    CanvasCardKind::ReferenceImage {
                        asset_path: "refs/alley_wet.png".into(),
                        width: 2048,
                        height: 1024,
                        source_linked: true,
                    },
                ),
            },
            CanvasAgentAction::AddCard {
                board_id: root,
                card: CanvasCard::new(
                    CanvasCardId(3),
                    "Viewport Lit",
                    [200.0, 20.0],
                    CanvasCardKind::ViewportCapture {
                        pin_id: SpatialPinId(1),
                        pass: ViewportPassKind::Lit,
                        resolution: [1280, 720],
                        capture_uri: "canvas://cap/01.png".into(),
                        linked_annotation_cards: vec![CanvasCardId(4)],
                    },
                ),
            },
            CanvasAgentAction::AddCard {
                board_id: root,
                card: CanvasCard::new(
                    CanvasCardId(4),
                    "Roof Mask",
                    [300.0, 20.0],
                    CanvasCardKind::SpatialAnnotation {
                        pin_id: SpatialPinId(1),
                        label: "Wet slate roof".into(),
                        prompt_override: None,
                        mask_radius_m: 4.0,
                        group: "roofs".into(),
                    },
                ),
            },
            CanvasAgentAction::AddCard {
                board_id: root,
                card: CanvasCard::new(
                    CanvasCardId(5),
                    "Splat Alley",
                    [400.0, 20.0],
                    CanvasCardKind::GeneratedAsset {
                        asset_kind: GeneratedAssetKind::GaussianSplat,
                        uri: "assets/alley.splat".into(),
                        seed: 42,
                        placed_node_id: NodeId::new(9, 1),
                        world_position: Some([1.0, 2.0, 3.0]),
                    },
                ),
            },
            CanvasAgentAction::AddCard {
                board_id: root,
                card: CanvasCard::new(
                    CanvasCardId(6),
                    "Puddle Scatter",
                    [500.0, 20.0],
                    CanvasCardKind::PcgRule {
                        rule_name: "puddle_scatter".into(),
                        seed_path: "world/fernbank/alley".into(),
                        density: 0.65,
                        parameters: pcg_params,
                    },
                ),
            },
            CanvasAgentAction::AddCard {
                board_id: root,
                card: CanvasCard::new(
                    CanvasCardId(7),
                    "Agent Dress Alley",
                    [600.0, 20.0],
                    CanvasCardKind::AgentTask {
                        agent_role: "EnvArtist".into(),
                        instruction: "Place 4 rain lamps along alley".into(),
                        status: AgentTaskStatus::AwaitingApproval,
                        requires_approval: true,
                        approved: false,
                    },
                ),
            },
            CanvasAgentAction::CreateDeck {
                board_id: root,
                deck: CanvasDeck {
                    id: CanvasDeckId(1),
                    name: "Alley Stack".into(),
                    card_ids: vec![CanvasCardId(1), CanvasCardId(2)],
                    active_index: 1,
                    position: [50.0, 300.0],
                },
            },
            CanvasAgentAction::ConnectCards {
                board_id: root,
                link: CanvasLink {
                    id: CanvasLinkId(1),
                    from_card: CanvasCardId(1),
                    from_port: "prompt".into(),
                    to_card: CanvasCardId(5),
                    to_port: "prompt".into(),
                    label: "generates".into(),
                },
            },
        ];

        let tx = ws
            .plan_transaction("Populate all card types", &actions, None)
            .expect("plan full workspace");
        ws.commit_transaction(tx, None)
            .expect("commit full workspace");

        let json = ws.to_json();
        let loaded = CanvasWorkspace::from_json(&json).expect("parse workspace JSON");

        assert_eq!(loaded.id, ws.id);
        assert_eq!(loaded.name, ws.name);
        assert_eq!(loaded.boards, ws.boards);
        assert_eq!(loaded.toolshelf, ws.toolshelf);
        assert_eq!(loaded.digest(), ws.digest());
    }

    #[test]
    fn mcp_tool_catalog_schema_completeness() {
        let catalog = canvas_mcp_tool_catalog();
        assert!(catalog.len() >= 8);

        let mut seen_names = BTreeSet::new();
        for tool in &catalog {
            assert!(
                seen_names.insert(tool.name.clone()),
                "duplicate MCP tool name: {}",
                tool.name
            );
            assert!(tool.name.starts_with("canvas."));
            assert!(!tool.category.is_empty());
            assert!(!tool.description.is_empty());
            assert!(!tool.returns.is_empty());
            assert!(!tool.parameters.is_empty());

            let schema = tool.to_json_schema();
            assert!(schema.contains("\"type\":\"object\""));
            assert!(schema.contains("\"properties\":{"));
            assert!(schema.contains("\"required\":["));
        }

        // Verify key agentic map-building tools are present.
        for required_tool in [
            "canvas.add_card",
            "canvas.connect_cards",
            "canvas.capture_viewport_pass",
            "canvas.run_local_model",
            "canvas.place_generated_prop",
            "canvas.undo_redo",
            "canvas.export_workspace_json",
        ] {
            assert!(
                seen_names.contains(required_tool),
                "missing required MCP tool: {required_tool}"
            );
        }
    }

    #[test]
    fn deterministic_fnv1a_workspace_digest() {
        // Construct two identical workspaces inserting cards in opposite order and with -0.0 vs +0.0.
        let mut ws_a = CanvasWorkspace::new("ws_det", "Determinism");
        let mut ws_b = CanvasWorkspace::new("ws_det", "Determinism");
        let root = CanvasBoardId(1);

        let tx_a = ws_a
            .plan_transaction(
                "Insert A then B",
                &[
                    CanvasAgentAction::AddCard {
                        board_id: root,
                        card: sample_prompt_card(1, "First", [0.0, -0.0]),
                    },
                    CanvasAgentAction::AddCard {
                        board_id: root,
                        card: sample_prompt_card(2, "Second", [100.0, 50.0]),
                    },
                ],
                None,
            )
            .unwrap();
        ws_a.commit_transaction(tx_a, None).unwrap();

        let tx_b = ws_b
            .plan_transaction(
                "Insert B then A",
                &[
                    CanvasAgentAction::AddCard {
                        board_id: root,
                        card: sample_prompt_card(2, "Second", [100.0, 50.0]),
                    },
                    CanvasAgentAction::AddCard {
                        board_id: root,
                        card: sample_prompt_card(1, "First", [-0.0, 0.0]),
                    },
                ],
                None,
            )
            .unwrap();
        ws_b.commit_transaction(tx_b, None).unwrap();

        assert_eq!(ws_a.digest(), ws_b.digest());

        // Any mutation changes the digest.
        let tx_move = ws_b
            .plan_transaction(
                "Nudge card",
                &[CanvasAgentAction::MoveCard {
                    board_id: root,
                    card_id: CanvasCardId(1),
                    new_position: [1.0, 0.0],
                }],
                None,
            )
            .unwrap();
        ws_b.commit_transaction(tx_move, None).unwrap();
        assert_ne!(ws_a.digest(), ws_b.digest());
    }

    #[test]
    fn toolshelf_local_model_hooks_and_atomic_plan_rejection() {
        let shelf = CanvasToolshelf::default_studio();
        assert_eq!(
            shelf
                .get("spatial.annotate_mask")
                .and_then(|t| t.local_model_hook.as_deref()),
            Some("sam-2.1-onnx")
        );
        assert_eq!(
            shelf
                .get("local.depth_estimate")
                .and_then(|t| t.local_model_hook.as_deref()),
            Some("depth-anything-3-onnx")
        );
        assert!(
            !shelf
                .tools_in_category(CanvasToolCategory::Image)
                .is_empty()
        );

        // Planning a transaction whose second action creates a cycle leaves workspace untouched.
        let ws = CanvasWorkspace::new("ws_err", "RollbackCheck");
        let root = ws.active_board_id;
        let err = ws.plan_transaction(
            "Invalid self-cycle batch",
            &[
                CanvasAgentAction::AddCard {
                    board_id: root,
                    card: sample_prompt_card(1, "Solo", [0.0, 0.0]),
                },
                CanvasAgentAction::ConnectCards {
                    board_id: root,
                    link: CanvasLink {
                        id: CanvasLinkId(1),
                        from_card: CanvasCardId(1),
                        from_port: "out".into(),
                        to_card: CanvasCardId(1),
                        to_port: "in".into(),
                        label: "bad".into(),
                    },
                },
            ],
            None,
        );
        assert!(matches!(err, Err(CanvasError::CycleDetected { .. })));
        assert!(ws.board(root).unwrap().cards.is_empty());
    }

    #[test]
    fn arbor_canvas_card_kinds_json_roundtrip_and_dock_pill_budget() {
        let mut ws = CanvasWorkspace::new("ws_arbor_cards", "Arbor Cards");
        let root = ws.active_board_id;
        let pills = ws.toolshelf.arbor_primary_dock_pills();
        assert_eq!(pills.len(), 5);
        assert!(pills.len() <= 5);

        let mut genome_params = BTreeMap::new();
        genome_params.insert("leaf_habit".into(), "evergreen".into());

        let actions = vec![
            CanvasAgentAction::AddCard {
                board_id: root,
                card: CanvasCard::new(
                    CanvasCardId(10),
                    "Aegean Pine DNA",
                    [0.0, 0.0],
                    CanvasCardKind::ArborGenome {
                        species_id: "aegean_pine".into(),
                        seed: 777,
                        genome_uri: "arbor://genomes/aegean_pine.dna".into(),
                        crown_shyness: 0.35,
                        apical_dominance: 0.82,
                        phototropism: 0.45,
                        max_age_years: 220.0,
                        parameters: genome_params,
                    },
                ),
            },
            CanvasAgentAction::AddCard {
                board_id: root,
                card: CanvasCard::new(
                    CanvasCardId(11),
                    "North Ridge Stand",
                    [300.0, 0.0],
                    CanvasCardKind::StandBiomeGraph {
                        biome_id: "coastal_pine_ridge".into(),
                        sector_bounds_min: [-50.0, 0.0, -50.0],
                        sector_bounds_max: [50.0, 40.0, 50.0],
                        density_per_ha: 340.0,
                        canopy_layers: 3,
                        soil_moisture: 0.58,
                        slope_limit_deg: 38.0,
                    },
                ),
            },
            CanvasAgentAction::AddCard {
                board_id: root,
                card: CanvasCard::new(
                    CanvasCardId(12),
                    "Mistral Wind LBM",
                    [600.0, 0.0],
                    CanvasCardKind::NiagaraModuleGraph {
                        emitter_name: "MistralWindField".into(),
                        module_stage: "LbmForce".into(),
                        wind_velocity: [6.5, 0.2, -3.1],
                        turbulence_strength: 0.42,
                        grid_resolution: [32, 16, 32],
                        bytecode_hash: 0xABCD_1234_5678_90EF,
                    },
                ),
            },
            CanvasAgentAction::AddCard {
                board_id: root,
                card: CanvasCard::new(
                    CanvasCardId(13),
                    "250yr Old Growth",
                    [900.0, 0.0],
                    CanvasCardKind::GenesisEpochTimeline {
                        epoch_label: "OldGrowth_250yr".into(),
                        epoch_years: 250.0,
                        climate_moisture: 0.64,
                        fire_disturbance_rate: 0.08,
                        pinned: true,
                        target_stand_node: NodeId::new(11, 1),
                    },
                ),
            },
            CanvasAgentAction::AddCard {
                board_id: root,
                card: CanvasCard::new(
                    CanvasCardId(14),
                    "Photo-to-DNA Cypress",
                    [1200.0, 0.0],
                    CanvasCardKind::PhotoToDnaExtract {
                        source_image_card: Some(CanvasCardId(2)),
                        sam_mask_model: "sam-2.1-onnx".into(),
                        depth_model: "depth-anything-3-onnx".into(),
                        extracted_species: "cupressus_sempervirens".into(),
                        confidence: 0.94,
                        recipe_uri: "arbor://recipes/cypress_01.json".into(),
                    },
                ),
            },
        ];

        let tx = ws
            .plan_transaction("Add Arbor cards", &actions, None)
            .unwrap();
        ws.commit_transaction(tx, None).unwrap();

        let json = ws.to_json();
        let reloaded = CanvasWorkspace::from_json(&json).unwrap();
        assert_eq!(reloaded.boards, ws.boards);
        assert_eq!(reloaded.digest(), ws.digest());
    }

    fn build_realistic_canvas_doc(target_bytes: usize) -> (CanvasWorkspace, String) {
        let mut ws = CanvasWorkspace::new("ws_bench", "Fernbank Alley Biome & Lighting Study");
        let root = ws.active_board_id;
        let mut actions = vec![CanvasAgentAction::AddSpatialPin {
            board_id: root,
            pin: sample_pin(1, ViewportPassKind::Lit),
        }];
        let mut card_id = 1u64;
        loop {
            let mut params = BTreeMap::new();
            params.insert("seed_biome".into(), format!("pine_ridge_{}", card_id % 16));
            params.insert("moisture_band".into(), "coastal_temperate_0.64".into());
            let card = match card_id % 4 {
                0 => CanvasCard {
                    id: CanvasCardId(card_id),
                    title: format!("Prompt Card #{card_id}: Foggy Alley Lanterns & Wet Cobblestones"),
                    position: [(card_id as f32) * 24.0, (card_id as f32) * 8.0],
                    size: [320.0, 220.0],
                    kind: CanvasCardKind::Prompt {
                        text: format!(
                            "Cinematic dusk lighting over wet slate cobblestones in alley sector {card_id}, warm amber sodium lanterns reflecting off shallow rain puddles, weathered brick facade with climbing ivy, atmospheric coastal mist."
                        ),
                        negative_prompt: Some(
                            "plastic sheen, flat ambient light, harsh posterization, low-res geometry artifacts".into(),
                        ),
                        model_hint: Some("local-flux-dev-fp8".into()),
                    },
                    tags: vec![
                        "lighting".into(),
                        "alley".into(),
                        format!("sector_{}", card_id % 8),
                    ],
                    provenance: CardProvenance {
                        author: "env-director".into(),
                        tool_id: Some("canvas.run_local_model".into()),
                        source_cards: if card_id > 1 {
                            vec![CanvasCardId(card_id - 1)]
                        } else {
                            vec![]
                        },
                        revision: (card_id % 7) as u32,
                    },
                },
                1 => CanvasCard {
                    id: CanvasCardId(card_id),
                    title: format!("Arbor Genome #{card_id}: Coastal Pine Old Growth"),
                    position: [(card_id as f32) * 24.0, 140.0],
                    size: [300.0, 200.0],
                    kind: CanvasCardKind::ArborGenome {
                        species_id: format!("pinus_halepensis_{}", card_id % 5),
                        seed: 10_000 + card_id,
                        genome_uri: format!("arbor://genomes/coastal_pine_{card_id}.dna"),
                        crown_shyness: 0.34,
                        apical_dominance: 0.78,
                        phototropism: 0.42,
                        max_age_years: 210.0,
                        parameters: params,
                    },
                    tags: vec!["arbor".into(), "foliage".into()],
                    provenance: CardProvenance {
                        author: "arbor-agent".into(),
                        tool_id: Some("arbor.extract_dna".into()),
                        source_cards: vec![],
                        revision: 2,
                    },
                },
                2 => CanvasCard {
                    id: CanvasCardId(card_id),
                    title: format!("Spatial Mask #{card_id}: Wet Roofline & Gutter Rim"),
                    position: [(card_id as f32) * 24.0, 280.0],
                    size: [280.0, 180.0],
                    kind: CanvasCardKind::SpatialAnnotation {
                        pin_id: SpatialPinId(1),
                        label: format!("Roofline rim reflection zone {card_id}"),
                        prompt_override: Some("subtle specular rim along wet slate tiles".into()),
                        mask_radius_m: 3.5 + (card_id % 5) as f32,
                        group: "roofs_north".into(),
                    },
                    tags: vec!["mask".into(), "sam2".into()],
                    provenance: CardProvenance {
                        author: "lookdev".into(),
                        tool_id: Some("spatial.annotate_mask".into()),
                        source_cards: vec![],
                        revision: 1,
                    },
                },
                _ => CanvasCard {
                    id: CanvasCardId(card_id),
                    title: format!("PCG Scatter #{card_id}: Puddle & Leaf Litter Rule"),
                    position: [(card_id as f32) * 24.0, 420.0],
                    size: [300.0, 190.0],
                    kind: CanvasCardKind::PcgRule {
                        rule_name: format!("puddle_litter_pass_{card_id}"),
                        seed_path: format!("world/fernbank/alley/sector_{card_id}"),
                        density: 0.62,
                        parameters: params,
                    },
                    tags: vec!["pcg".into(), "ground".into()],
                    provenance: CardProvenance {
                        author: "pcg-planner".into(),
                        tool_id: None,
                        source_cards: vec![],
                        revision: 3,
                    },
                },
            };
            actions.push(CanvasAgentAction::AddCard {
                board_id: root,
                card,
            });
            card_id += 1;
            if 2_500 + (card_id as usize) * 515 >= target_bytes {
                break;
            }
        }
        let tx = ws
            .plan_transaction("bench build", &actions, None)
            .expect("plan bench");
        ws.commit_transaction(tx, None).expect("commit bench");
        let json = ws.to_json();
        (ws, json)
    }

    #[test]
    fn fcanvas_deep_nesting_rejects_without_stack_overflow() {
        let deep_arr = format!("{}{}", "[".repeat(2048), "]".repeat(2048));
        let deep_obj_open = "{\"a\":".repeat(2048);
        let deep_obj_closed = format!("{deep_obj_open}0{}", "}".repeat(2048));

        for payload in [&deep_arr, &deep_obj_open, &deep_obj_closed] {
            let err = CanvasWorkspace::from_json(payload).expect_err("deep nesting must fail");
            assert!(
                matches!(err, CanvasError::JsonParseError(_)),
                "expected JsonParseError, got {err:?}"
            );
        }
    }

    #[test]
    fn fcanvas_utf16_surrogates_and_unicode_roundtrip() {
        let mut ws = CanvasWorkspace::new("ws_unicode", "東京 Alley Canvas 🎨");
        let root = ws.active_board_id;
        let tx = ws
            .plan_transaction(
                "Add emoji and CJK card",
                &[CanvasAgentAction::AddCard {
                    board_id: root,
                    card: CanvasCard::new(
                        CanvasCardId(1),
                        "夕暮れの路地 🌲",
                        [0.0, 0.0],
                        CanvasCardKind::Prompt {
                            text: "Neon rain reflection 🚀 漢字テスト".into(),
                            negative_prompt: Some("blurry".into()),
                            model_hint: None,
                        },
                    ),
                }],
                None,
            )
            .expect("plan unicode card");
        ws.commit_transaction(tx, None).expect("commit unicode card");

        // Verify direct UTF-8 round-trip (emoji + CJK).
        let direct_json = ws.to_json();
        let reloaded = CanvasWorkspace::from_json(&direct_json).expect("direct unicode parse");
        assert_eq!(reloaded.digest(), ws.digest());
        assert_eq!(reloaded.name, "東京 Alley Canvas 🎨");
        assert_eq!(
            reloaded.board(root).unwrap().cards[&CanvasCardId(1)].title,
            "夕暮れの路地 🌲"
        );

        // Verify RFC 8259 UTF-16 surrogate pair escape decoding (\uD83D\uDE80 -> 🚀).
        let escaped_json = direct_json.replace('🚀', "\\uD83D\\uDE80");
        assert!(escaped_json.contains("\\uD83D\\uDE80"));
        let from_surrogate =
            CanvasWorkspace::from_json(&escaped_json).expect("surrogate pair must decode");
        assert_eq!(from_surrogate.digest(), ws.digest());
        match &from_surrogate.board(root).unwrap().cards[&CanvasCardId(1)].kind {
            CanvasCardKind::Prompt { text, .. } => {
                assert_eq!(text, "Neon rain reflection 🚀 漢字テスト");
            }
            other => panic!("unexpected card kind: {other:?}"),
        }

        // Verify lone high/low surrogates and broken surrogate pairs return Err.
        for bad_escape in ["\\uD83D", "\\uDE80", "\\uD83D\\u0041", "\\uDC00\\uD800"] {
            let bad_json = direct_json.replace('🚀', bad_escape);
            let res = CanvasWorkspace::from_json(&bad_json);
            assert!(
                matches!(res, Err(CanvasError::JsonParseError(_))),
                "lone/invalid surrogate {bad_escape} must fail, got {res:?}"
            );
        }
    }

    #[test]
    fn fcanvas_numeric_u64_fields_and_invalid_inputs() {
        let ws = CanvasWorkspace::new("ws_num_u64", "Numeric ID Compat");
        // Replace string-encoded u64 fields with raw JSON numbers to ensure backward compat.
        let json = ws
            .to_json()
            .replace("\"active_board_id\":\"1\"", "\"active_board_id\":1")
            .replace("\"next_tx_id\":\"1\"", "\"next_tx_id\":1")
            .replace("\"id\":\"1\"", "\"id\":1");
        let parsed = CanvasWorkspace::from_json(&json).expect("numeric u64 fields must parse");
        assert_eq!(parsed.digest(), ws.digest());

        // Trailing non-whitespace characters must fail.
        let trailing = format!("{} trailing", ws.to_json());
        assert!(matches!(
            CanvasWorkspace::from_json(&trailing),
            Err(CanvasError::JsonParseError(_))
        ));

        // Negative u64 must fail.
        let neg = ws
            .to_json()
            .replace("\"next_tx_id\":\"1\"", "\"next_tx_id\":-5");
        assert!(matches!(
            CanvasWorkspace::from_json(&neg),
            Err(CanvasError::JsonParseError(_))
        ));
    }

    #[test]
    fn fcanvas_large_200kb_linear_parse_time() {
        let (ws, json) = build_realistic_canvas_doc(220_000);
        assert!(
            json.len() >= 200_000,
            "expected >= 200 KB doc, got {} bytes",
            json.len()
        );
        let t0 = std::time::Instant::now();
        let loaded = CanvasWorkspace::from_json(&json).expect("200KB+ canvas must parse");
        let elapsed = t0.elapsed();
        assert_eq!(loaded.digest(), ws.digest());
        // Old O(N^2) parser took hundreds of ms in release and seconds in debug; O(N) takes <5ms release / <50ms debug.
        assert!(
            elapsed.as_millis() < 500,
            "200KB+ canvas parse took {elapsed:?}, expected linear O(N) milliseconds"
        );
    }

    #[test]
    fn bench_fcanvas_parse_scaling() {
        use std::hint::black_box;
        use std::time::Instant;

        println!("\n=== foreplay-atlas .fcanvas Parse Scaling ===");
        for (label, target, iters) in [
            ("10 KB", 10_240usize, 40usize),
            ("100 KB", 102_400usize, 20usize),
            ("500 KB", 512_000usize, 10usize),
        ] {
            let (ws, json) = build_realistic_canvas_doc(target);
            let digest = ws.digest();
            let warm = CanvasWorkspace::from_json(black_box(&json)).expect("warmup parse");
            assert_eq!(warm.digest(), digest);

            let mut times_us = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let res = CanvasWorkspace::from_json(black_box(&json)).expect("bench parse");
                black_box(&res);
                times_us.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            times_us.sort_by(|a, b| a.total_cmp(b));
            let min = times_us[0];
            let p50 = times_us[times_us.len() / 2];
            let p99 = times_us[(times_us.len() * 99) / 100];
            let mb_s = (json.len() as f64) / p50;
            println!(
                "  {label:6} ({:6} B, {:3} cards): min={:8.1} us  p50={:8.1} us  p99={:8.1} us  ({:.1} MB/s)",
                json.len(),
                ws.board(ws.active_board_id).unwrap().cards.len(),
                min,
                p50,
                p99,
                mb_s
            );
        }
    }
}
