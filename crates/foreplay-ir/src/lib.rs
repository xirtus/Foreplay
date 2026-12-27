//! Canonical Gameplay Intermediate Representation (`foreplay-ir`).
//!
//! Unites Foreplay's four frontends (Visual Editor, Rust/TS/GDScript code,
//! Visual Graph, and the AI Harness) around one deterministic, git-diffable,
//! borrow-safe data model.

pub mod catalog;
pub mod continuum_recipe;
pub mod iguazu;
pub mod curves_noise;
pub mod flora_patch;
pub mod flora_recipe;
pub mod fscn;
pub mod oracle_trace;
pub mod project;
pub mod rainline_bank;
pub mod road;
pub mod rock_finish;
pub mod rock_recipe;
pub mod shore_recipe;
pub mod terrain_recipe;
pub mod tessera_recipe;
pub mod trim_mip_tail;
pub mod trim_sheet;

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::num::NonZeroU32;

pub use catalog::{
    NodeCategory, NodeClassSpec, SignalSpec, builtin_node_catalog, get_node_class, is_subclass_of,
};
pub use continuum_recipe::{
    AUTHORED_EFFECT_SCHEMA, CONTINUUM_CANONICAL_SOURCE_REVISION, CONTINUUM_PROOF_SOURCE_REVISION,
    CONTINUUM_RECIPE_FORMAT_VERSION, CONTINUUM_RECIPE_KIND, CONTINUUM_RECIPE_SCHEMA,
    CONTINUUM_EFFECT_DEFAULT_ENABLED, CONTINUUM_EFFECT_ENABLED_PROPERTY,
    CONTINUUM_EFFECT_NODE_CLASS, CONTINUUM_EFFECT_RECIPE_PROPERTY,
    CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY, ContinuumBudget, ContinuumBudgetTier,
    ContinuumCapability, ContinuumEffectNode, ContinuumEffectRecipeSource,
    ContinuumEmitterConfigValues, ContinuumEmitterRecipe, ContinuumEmitterShape, ContinuumFallback,
    ContinuumForces, ContinuumLengthUnit, ContinuumRecipe, ContinuumRecipeError,
    ContinuumRibbonRecipe, ContinuumTimeUnit, ContinuumUnits,
};
pub use iguazu::{IGUAZU_EFFECT_NODE_CLASS, is_iguazu_effect_class};
pub use curves_noise::{
    CellularDistanceFunction, CellularReturnType, Curve, Curve2D, Curve2DSample, Curve3D,
    Curve3DSample, CurvePoint, CurvePoint2D, CurvePoint3D, DomainWarpFractalType, DomainWarpType,
    FastNoiseLite, FractalType, Gradient1D, Gradient2D, Gradient2DFill, Gradient2DRepeat,
    GradientColorSpace, GradientInterpolationMode, GradientStop, NoiseTextureGenerator, NoiseType,
    PathFollow2D, PathFollow3D, PathFollow3DRotationMode, TangentMode,
};
pub use fscn::FscnParseError;
pub use oracle_trace::{
    ORACLE_TRACE_SCHEMA_VERSION, OracleDiffReport, OracleDivergence, OracleFrame, OracleTolerance,
    OracleTrace, SpecSheetHarness, diff_traces, verify_sheet_determinism_and_finiteness,
};
pub use project::{InputBinding, InputMapIr, ProjectSettingsIr};
pub use tessera_recipe::{
    TESSERA_CANONICAL_SOURCE_REVISION, TESSERA_GEOMETRY_RECIPE_FORMAT_VERSION,
    TESSERA_GEOMETRY_RECIPE_KIND, TESSERA_GEOMETRY_RECIPE_SCHEMA, TesseraCapability,
    TesseraClusterBuildConfig, TesseraEncodeConfig, TesseraFallback, TesseraGeometryBudget,
    TesseraGeometryRecipe, TesseraLengthUnit, TesseraLodConfig, TesseraRecipeError,
    TesseraScreenUnit, TesseraSourceGeometry, TesseraUnits, TesseraVertexProfile,
    TesseraVramBudget,
};
pub use trim_mip_tail::{
    TRIM_MIP_TAIL_FORMAT_VERSION, TRIM_MIP_TAIL_MAX_MIP_LEVEL, TRIM_MIP_TAIL_SCHEMA,
    TrimMipTailArtifact, TrimMipTailError, TrimMipTailLevel, TrimMipTailManifest,
    TrimMipTailRegion, TrimMipTailRegionReport, TrimMipTailSampling, TrimMipTailSamplingScope,
    TrimMipTailValidationReport, trim_atlas_required_padding_px, trim_mip_tail_dimension,
};
pub use trim_sheet::{
    MAX_TRIM_SHEET_REGIONS, TRIM_SHEET_DENSITY_TOLERANCE, TRIM_SHEET_FORMAT_VERSION, TexelDensity,
    TexelDensityContract, TexelDensityException, TexelDensitySummary, TexelDensityTriangle,
    TexelDensityValidation, TrimSheetCapPolicy, TrimSheetCoverage, TrimSheetError,
    TrimSheetOrientation, TrimSheetPhysicalRect, TrimSheetPixelRect, TrimSheetRect,
    TrimSheetRegion, TrimSheetSpec, triangle_texel_density_px_per_m,
};

/// Generational handle identifying a `Node` in a `SceneTree` or `IrScene`.
/// Mirrors Godot's `ObjectID` without raw pointer aliasing or `RefCell` cycles.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct NodeId {
    pub index: u32,
    pub generation: NonZeroU32,
}

impl NodeId {
    pub const fn new(index: u32, generation: u32) -> Option<Self> {
        match NonZeroU32::new(generation) {
            Some(gen_nz) => Some(Self {
                index,
                generation: gen_nz,
            }),
            None => None,
        }
    }
}

/// Generational handle identifying an immutable or COW `Resource`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct ResourceId {
    pub index: u32,
    pub generation: NonZeroU32,
}

/// Typed low-level Server Resource ID (`RenderingServer`, `PhysicsServer3D`, `AudioServer`).
/// Mirrors Godot's `RID` with compile-time server-domain tagging.
#[derive(PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rid<Tag> {
    pub raw: u64,
    _tag: PhantomData<fn() -> Tag>,
}

impl<Tag> Clone for Rid<Tag> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Tag> Copy for Rid<Tag> {}

impl<Tag> fmt::Debug for Rid<Tag> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Rid({})", self.raw)
    }
}

impl<Tag> Rid<Tag> {
    pub const fn from_raw(raw: u64) -> Self {
        Self {
            raw,
            _tag: PhantomData,
        }
    }
}

/// Canonical dynamically-typed value for Inspector drawers, `.fscn`/`.tscn` serialization,
/// `FeelSpec` live tuning, and AI Agent JSON-RPC inspection.
/// Mirrors Godot's `Variant`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum IrValue {
    Nil,
    Bool(bool),
    I64(i64),
    F64(f64),
    String(String),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Quat([f32; 4]),
    Color([f32; 4]),
    NodePath(String),
    ResourcePath(String),
    Array(Vec<IrValue>),
    Map(BTreeMap<String, IrValue>),
}

/// 3JSE-inspired `FeelSpec` tuning knob bound directly to a component/node property.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct FeelSpecKnob {
    pub key: String,
    pub intent: String,
    pub unit: String,
    pub min: f64,
    pub max: f64,
    pub default_value: f64,
}

/// Reflection contract implemented via `#[derive(ForeplayNode)]` in Phase 1.
pub trait ReflectNode {
    fn class_name(&self) -> &'static str;
    fn feel_specs(&self) -> &[FeelSpecKnob] {
        &[]
    }
    fn export_properties(&self) -> BTreeMap<String, IrValue>;
    fn apply_property(&mut self, name: &str, value: IrValue) -> Result<(), IrError>;
}

/// A single node inside an `IrScene` (`BTreeMap` guarantees deterministic `.fscn` git diffs).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct IrNode {
    pub id: NodeId,
    pub name: String,
    pub class_name: String,
    pub parent: Option<NodeId>,
    /// Optional `res://` path to an instanced `PackedScene` (`instance=ExtResource(...)`).
    pub instance_scene: Option<String>,
    pub properties: BTreeMap<String, IrValue>,
    pub groups: Vec<String>,
}

/// Typed signal wire (`Mirrors SceneState::ConnectionData` in Godot).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Serialize, Deserialize)]
pub struct SignalConnection {
    pub from_node: NodeId,
    pub signal_name: String,
    pub to_node: NodeId,
    pub method_name: String,
}

/// Canonical serializable scene representation shared by Editor, Code, Graph, and AI Harness.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct IrScene {
    pub name: String,
    pub nodes: BTreeMap<NodeId, IrNode>,
    pub connections: Vec<SignalConnection>,
    pub feel_overrides: BTreeMap<String, f64>,
}

impl IrScene {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    /// Deterministic `.fscn` text emission (sorted keys guarantee clean git merges).
    pub fn to_fscn_string(&self) -> String {
        let mut out = format!(
            "[foreplay_scene name=\"{}\" format=1]\n",
            fscn::escape_str(&self.name)
        );
        for (key, val) in &self.feel_overrides {
            out.push_str(&format!(
                "[feel_spec key=\"{}\" value={}]\n",
                fscn::escape_str(key),
                fscn::format_f64(*val)
            ));
        }
        for node in self.nodes.values() {
            out.push_str(&format!(
                "\n[node id=\"{}:{}\" name=\"{}\" type=\"{}\"",
                node.id.index,
                node.id.generation,
                fscn::escape_str(&node.name),
                fscn::escape_str(&node.class_name)
            ));
            if let Some(parent) = node.parent {
                out.push_str(&format!(
                    " parent=\"{}:{}\"",
                    parent.index, parent.generation
                ));
            }
            if let Some(inst) = &node.instance_scene {
                out.push_str(&format!(" instance=\"{}\"", fscn::escape_str(inst)));
            }
            if !node.groups.is_empty() {
                out.push_str(" groups=[");
                for (i, g) in node.groups.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&format!("\"{}\"", fscn::escape_str(g)));
                }
                out.push(']');
            }
            out.push_str("]\n");
            for (k, v) in &node.properties {
                out.push_str(&format!("{k} = {}\n", fscn::serialize_ir_value(v)));
            }
        }
        for conn in &self.connections {
            out.push_str(&format!(
                "\n[connection signal=\"{}\" from=\"{}:{}\" to=\"{}:{}\" method=\"{}\"]\n",
                fscn::escape_str(&conn.signal_name),
                conn.from_node.index,
                conn.from_node.generation,
                conn.to_node.index,
                conn.to_node.generation,
                fscn::escape_str(&conn.method_name)
            ));
        }
        out
    }

    /// Lossless, zero-panic parser converting `.fscn` document text into `IrScene`.
    pub fn from_fscn_str(input: &str) -> Result<Self, FscnParseError> {
        fscn::parse_fscn(input)
    }

    /// Checks if setting `child`'s parent to `candidate_parent` would produce a cycle in the hierarchy.
    pub fn would_create_cycle(&self, child: NodeId, candidate_parent: Option<NodeId>) -> bool {
        let Some(parent) = candidate_parent else {
            return false;
        };
        if child == parent {
            return true;
        }
        let ancestors = self.ancestors_of(parent);
        ancestors.contains(&child)
    }

    /// Returns the sequence of ancestors from the node's immediate parent up to the root.
    pub fn ancestors_of(&self, node: NodeId) -> Vec<NodeId> {
        let mut ancestors = Vec::new();
        let mut current = node;
        let mut visited = std::collections::BTreeSet::new();
        visited.insert(current);
        while let Some(n) = self.nodes.get(&current) {
            if let Some(parent) = n.parent {
                if !visited.insert(parent) {
                    break;
                }
                ancestors.push(parent);
                current = parent;
            } else {
                break;
            }
        }
        ancestors
    }
}

/// Errors produced by `IrScene` mutations or `EditorCommand` replay.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum IrError {
    NodeAlreadyExists(NodeId),
    NodeNotFound(NodeId),
    PropertyNotFound(String),
    InvalidHierarchyCycle(NodeId),
    ConnectionAlreadyExists(SignalConnection),
    ConnectionNotFound(SignalConnection),
    InvalidRoad(String),
    InvalidTerrainRecipe(String),
    InvalidRockRecipe(String),
    InvalidFloraRecipe(String),
    InvalidShoreRecipe(String),
}

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NodeAlreadyExists(id) => write!(f, "node already exists: {id:?}"),
            Self::NodeNotFound(id) => write!(f, "node not found: {id:?}"),
            Self::PropertyNotFound(prop) => write!(f, "property not found: {prop}"),
            Self::InvalidHierarchyCycle(id) => write!(f, "cycle detected reparenting {id:?}"),
            Self::ConnectionAlreadyExists(c) => {
                write!(f, "signal connection already exists: {c:?}")
            }
            Self::ConnectionNotFound(c) => write!(f, "signal connection not found: {c:?}"),
            Self::InvalidRoad(reason) => write!(f, "invalid road: {reason}"),
            Self::InvalidTerrainRecipe(reason) => write!(f, "invalid terrain recipe: {reason}"),
            Self::InvalidRockRecipe(reason) => write!(f, "invalid RockForge recipe: {reason}"),
            Self::InvalidFloraRecipe(reason) => write!(f, "invalid Flora recipe: {reason}"),
            Self::InvalidShoreRecipe(reason) => write!(f, "invalid Neptune shore recipe: {reason}"),
        }
    }
}

impl std::error::Error for IrError {}

/// Invertible command bus shared by `foreplay-editor` (Undo/Redo) and `foreplay-harness` (MCP Agent API).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum EditorCommand {
    InsertNode {
        node: IrNode,
    },
    RemoveNode {
        node: IrNode,
    },
    SetProperty {
        node_id: NodeId,
        key: String,
        old_value: Option<IrValue>,
        new_value: Option<IrValue>,
    },
    TuneFeelSpec {
        key: String,
        old_value: Option<f64>,
        new_value: Option<f64>,
    },
    RenameNode {
        node_id: NodeId,
        old_name: String,
        new_name: String,
    },
    ReparentNode {
        node_id: NodeId,
        old_parent: Option<NodeId>,
        new_parent: Option<NodeId>,
    },
    ConnectSignal {
        connection: SignalConnection,
    },
    DisconnectSignal {
        connection: SignalConnection,
    },
    SetGroups {
        node_id: NodeId,
        old_groups: Vec<String>,
        new_groups: Vec<String>,
    },
    Batch {
        label: String,
        commands: Vec<EditorCommand>,
    },
}

fn is_bound_terrain_cave_source(scene: &IrScene, source: NodeId) -> bool {
    scene
        .nodes
        .values()
        .any(|node| terrain_recipe::TerrainRockCaveBindings::contains_source(node, source))
}

impl EditorCommand {
    /// Returns the exact inverse command so Undo/Redo is mathematically invertible.
    pub fn inverse(&self) -> Self {
        match self {
            Self::InsertNode { node } => Self::RemoveNode { node: node.clone() },
            Self::RemoveNode { node } => Self::InsertNode { node: node.clone() },
            Self::SetProperty {
                node_id,
                key,
                old_value,
                new_value,
            } => Self::SetProperty {
                node_id: *node_id,
                key: key.clone(),
                old_value: new_value.clone(),
                new_value: old_value.clone(),
            },
            Self::TuneFeelSpec {
                key,
                old_value,
                new_value,
            } => Self::TuneFeelSpec {
                key: key.clone(),
                old_value: *new_value,
                new_value: *old_value,
            },
            Self::RenameNode {
                node_id,
                old_name,
                new_name,
            } => Self::RenameNode {
                node_id: *node_id,
                old_name: new_name.clone(),
                new_name: old_name.clone(),
            },
            Self::ReparentNode {
                node_id,
                old_parent,
                new_parent,
            } => Self::ReparentNode {
                node_id: *node_id,
                old_parent: *new_parent,
                new_parent: *old_parent,
            },
            Self::ConnectSignal { connection } => Self::DisconnectSignal {
                connection: connection.clone(),
            },
            Self::DisconnectSignal { connection } => Self::ConnectSignal {
                connection: connection.clone(),
            },
            Self::SetGroups {
                node_id,
                old_groups,
                new_groups,
            } => Self::SetGroups {
                node_id: *node_id,
                old_groups: new_groups.clone(),
                new_groups: old_groups.clone(),
            },
            Self::Batch { label, commands } => Self::Batch {
                label: label.clone(),
                commands: commands.iter().rev().map(Self::inverse).collect(),
            },
        }
    }

    /// Applies this command deterministically to an `IrScene`.
    pub fn apply(&self, scene: &mut IrScene) -> Result<(), IrError> {
        match self {
            Self::InsertNode { node } => {
                if scene.nodes.contains_key(&node.id) {
                    return Err(IrError::NodeAlreadyExists(node.id));
                }
                if node.class_name == road::ROAD_CLASS {
                    road::RoadSpec::from_node(node).map_err(IrError::InvalidRoad)?;
                    let terrain =
                        road::RoadTerrain::from_node(node).map_err(IrError::InvalidRoad)?;
                    if let Some(value) = node.properties.get(road::ROAD_SURFACE_STATE_PROPERTY) {
                        if terrain.is_none() {
                            return Err(IrError::InvalidRoad(
                                "road surface checkpoints require bound terrain".into(),
                            ));
                        }
                        road::validate_surface_checkpoint(value).map_err(IrError::InvalidRoad)?;
                    }
                    if let Some(value) = node.properties.get(road::ROAD_NEPTUNE_STATE_PROPERTY) {
                        if !node
                            .properties
                            .contains_key(road::ROAD_SURFACE_STATE_PROPERTY)
                        {
                            return Err(IrError::InvalidRoad(
                                "Neptune receiver checkpoint requires road surface state".into(),
                            ));
                        }
                        road::validate_surface_checkpoint(value).map_err(IrError::InvalidRoad)?;
                    }
                    if let Some(junction) =
                        road::RoadTJunction::from_node(node).map_err(IrError::InvalidRoad)?
                    {
                        junction
                            .validate_attachment(scene, node.id)
                            .map_err(IrError::InvalidRoad)?;
                    }
                }
                if node.class_name == road::ROAD_CROSSING_CLASS {
                    road::RoadCrossingSpec::from_node(node).map_err(IrError::InvalidRoad)?;
                    road::RoadTerrain::from_node(node)
                        .map_err(IrError::InvalidRoad)?
                        .ok_or_else(|| {
                            IrError::InvalidRoad("road crossing requires bound terrain".into())
                        })?;
                }
                if node.class_name == terrain_recipe::TERRAIN_RECIPE_CLASS {
                    terrain_recipe::TerrainRecipeBinding::from_node(node)
                        .map_err(IrError::InvalidTerrainRecipe)?;
                }
                if node
                    .properties
                    .contains_key(terrain_recipe::ROCK_TERRAIN_CAVES_PROPERTY)
                {
                    terrain_recipe::TerrainRockCaveBindings::from_node(node)
                        .map_err(IrError::InvalidTerrainRecipe)?;
                }
                if node
                    .properties
                    .contains_key(rock_recipe::ROCK_RECIPE_PROPERTY)
                {
                    rock_recipe::RockRecipeBinding::from_node(node)
                        .map_err(IrError::InvalidRockRecipe)?;
                }
                if let Some(value) = node.properties.get(shore_recipe::SHORE_RECIPE_PROPERTY) {
                    shore_recipe::ShoreRecipe::from_value(value)
                        .map_err(IrError::InvalidShoreRecipe)?;
                }
                flora_recipe::FloraRecipe::from_node(node).map_err(IrError::InvalidFloraRecipe)?;
                flora_patch::FloraPatchRecipe::from_node(node)
                    .map_err(IrError::InvalidFloraRecipe)?;
                scene.nodes.insert(node.id, node.clone());
                Ok(())
            }
            Self::RemoveNode { node } => {
                if node.class_name == road::ROAD_CLASS
                    && scene.nodes.values().any(|candidate| {
                        road::RoadTJunction::from_node(candidate)
                            .is_ok_and(|junction| junction.is_some_and(|j| j.through == node.id))
                    })
                {
                    return Err(IrError::InvalidRoad(
                        "detach the branch before removing its through road".into(),
                    ));
                }
                if is_bound_terrain_cave_source(scene, node.id) {
                    return Err(IrError::InvalidTerrainRecipe(
                        "detach the terrain cave before removing its RockForge source".into(),
                    ));
                }
                scene
                    .nodes
                    .remove(&node.id)
                    .ok_or(IrError::NodeNotFound(node.id))?;
                Ok(())
            }
            Self::SetProperty {
                node_id,
                key,
                old_value,
                new_value,
            } => {
                let is_cave_source = key == rock_recipe::ROCK_RECIPE_PROPERTY
                    && is_bound_terrain_cave_source(scene, *node_id);
                if key == road::ROAD_JUNCTION_PROPERTY
                    && scene
                        .nodes
                        .get(node_id)
                        .is_some_and(|node| node.class_name == road::ROAD_CLASS)
                    && let Some(value) = new_value
                {
                    road::RoadTJunction::from_value(value)
                        .and_then(|junction| junction.validate_attachment(scene, *node_id))
                        .map_err(IrError::InvalidRoad)?;
                }
                let target = scene
                    .nodes
                    .get_mut(node_id)
                    .ok_or(IrError::NodeNotFound(*node_id))?;
                if target.class_name == terrain_recipe::TERRAIN_RECIPE_CLASS
                    && key == terrain_recipe::TERRAIN_RECIPE_PROPERTY
                {
                    if target.properties.get(key) != old_value.as_ref() {
                        return Err(IrError::InvalidTerrainRecipe(
                            "stale terrain recipe edit".into(),
                        ));
                    }
                    let value = new_value.as_ref().ok_or_else(|| {
                        IrError::InvalidTerrainRecipe(
                            "terrain recipe requires an accepted binding".into(),
                        )
                    })?;
                    terrain_recipe::TerrainRecipeBinding::from_value(value)
                        .map_err(IrError::InvalidTerrainRecipe)?;
                }
                if key == terrain_recipe::ROCK_TERRAIN_CAVES_PROPERTY {
                    if target.class_name != terrain_recipe::TERRAIN_RECIPE_CLASS
                        || target.properties.get(key) != old_value.as_ref()
                    {
                        return Err(IrError::InvalidTerrainRecipe(
                            "stale or invalid terrain cave edit".into(),
                        ));
                    }
                    if let Some(value) = new_value {
                        terrain_recipe::TerrainRockCaveBindings::from_value(value)
                            .map_err(IrError::InvalidTerrainRecipe)?;
                    }
                }
                if key == rock_recipe::ROCK_RECIPE_PROPERTY {
                    if target.properties.get(key) != old_value.as_ref() {
                        return Err(IrError::InvalidRockRecipe(
                            "stale RockForge recipe edit".into(),
                        ));
                    }
                    if is_cave_source && new_value.is_none() {
                        return Err(IrError::InvalidRockRecipe(
                            "detach the terrain cave before removing its source recipe".into(),
                        ));
                    }
                    if let Some(value) = new_value {
                        if target.class_name != rock_recipe::ROCK_RECIPE_CLASS
                            && !target.properties.contains_key("rock_archetype")
                        {
                            return Err(IrError::InvalidRockRecipe(
                                "expected a RockForge node".into(),
                            ));
                        }
                        let binding = rock_recipe::RockRecipeBinding::from_value(value)
                            .map_err(IrError::InvalidRockRecipe)?;
                        if is_cave_source
                            && !matches!(
                                binding.recipe.output,
                                rock_recipe::RockOutput::Cave | rock_recipe::RockOutput::Tunnel
                            )
                        {
                            return Err(IrError::InvalidRockRecipe(
                                "detach the terrain cave before changing its source to another output".into(),
                            ));
                        }
                    }
                }
                if key == flora_recipe::FLORA_RECIPE_PROPERTY {
                    if target.class_name != flora_recipe::FLORA_TREE_CLASS
                        || target.properties.get(key) != old_value.as_ref()
                    {
                        return Err(IrError::InvalidFloraRecipe(
                            "stale or invalid Flora recipe edit".into(),
                        ));
                    }
                    if let Some(value) = new_value {
                        flora_recipe::FloraRecipe::from_value(value)
                            .map_err(IrError::InvalidFloraRecipe)?;
                    }
                }
                if key == flora_patch::FLORA_PATCH_PROPERTY {
                    if target.class_name != flora_recipe::FLORA_TREE_CLASS
                        || target.properties.get(key) != old_value.as_ref()
                        || flora_recipe::FloraRecipe::from_node(target)
                            .map_err(IrError::InvalidFloraRecipe)?
                            .is_none()
                    {
                        return Err(IrError::InvalidFloraRecipe(
                            "stale or invalid Flora patch edit".into(),
                        ));
                    }
                    if let Some(value) = new_value {
                        flora_patch::FloraPatchRecipe::from_value(value)
                            .map_err(IrError::InvalidFloraRecipe)?;
                    }
                }
                if key == shore_recipe::SHORE_RECIPE_PROPERTY {
                    if target.properties.get(key) != old_value.as_ref() {
                        return Err(IrError::InvalidShoreRecipe(
                            "stale shore recipe edit".into(),
                        ));
                    }
                    if let Some(value) = new_value {
                        shore_recipe::ShoreRecipe::from_value(value)
                            .map_err(IrError::InvalidShoreRecipe)?;
                    }
                }
                if target.class_name == road::ROAD_CLASS && key == road::ROAD_SPEC_PROPERTY {
                    if target.properties.get(key) != old_value.as_ref() {
                        return Err(IrError::InvalidRoad("stale road edit".into()));
                    }
                    road::RoadSpec::from_value(new_value.as_ref()).map_err(IrError::InvalidRoad)?;
                }
                if target.class_name == road::ROAD_CLASS
                    && matches!(
                        key.as_str(),
                        road::ROAD_SPEC_PROPERTY
                            | road::ROAD_TERRAIN_PROPERTY
                            | road::ROAD_JUNCTION_PROPERTY
                    )
                    && new_value.as_ref() != old_value.as_ref()
                    && target
                        .properties
                        .contains_key(road::ROAD_SURFACE_STATE_PROPERTY)
                {
                    return Err(IrError::InvalidRoad(
                        "clear the road surface checkpoint before changing its authored geometry"
                            .into(),
                    ));
                }
                if matches!(
                    target.class_name.as_str(),
                    road::ROAD_CLASS | road::ROAD_CROSSING_CLASS
                ) && key == road::ROAD_TERRAIN_PROPERTY
                {
                    if target.properties.get(key) != old_value.as_ref() {
                        return Err(IrError::InvalidRoad("stale road terrain edit".into()));
                    }
                    if let Some(value) = new_value {
                        if old_value.as_ref() != Some(value) {
                            road::RoadTerrain::from_value(value).map_err(IrError::InvalidRoad)?;
                        }
                    } else if target.class_name == road::ROAD_CROSSING_CLASS {
                        return Err(IrError::InvalidRoad(
                            "road crossing requires bound terrain".into(),
                        ));
                    }
                }
                if target.class_name == road::ROAD_CLASS
                    && key == road::ROAD_JUNCTION_PROPERTY
                    && target.properties.get(key) != old_value.as_ref()
                {
                    return Err(IrError::InvalidRoad("stale road junction edit".into()));
                }
                if target.class_name == road::ROAD_CROSSING_CLASS
                    && key == road::ROAD_CROSSING_PROPERTY
                {
                    if target.properties.get(key) != old_value.as_ref() {
                        return Err(IrError::InvalidRoad("stale crossing edit".into()));
                    }
                    road::RoadCrossingSpec::from_value(new_value.as_ref())
                        .map_err(IrError::InvalidRoad)?;
                }
                if target.class_name == road::ROAD_CLASS && key == road::ROAD_SURFACE_STATE_PROPERTY
                {
                    if target.properties.get(key) != old_value.as_ref() {
                        return Err(IrError::InvalidRoad("stale road surface edit".into()));
                    }
                    if let Some(value) = new_value {
                        if !target.properties.contains_key(road::ROAD_TERRAIN_PROPERTY) {
                            return Err(IrError::InvalidRoad(
                                "road surface checkpoints require bound terrain".into(),
                            ));
                        }
                        road::validate_surface_checkpoint(value).map_err(IrError::InvalidRoad)?;
                    } else if target
                        .properties
                        .contains_key(road::ROAD_NEPTUNE_STATE_PROPERTY)
                    {
                        return Err(IrError::InvalidRoad(
                            "clear the paired Neptune receiver before clearing road state".into(),
                        ));
                    }
                }
                if target.class_name == road::ROAD_CLASS && key == road::ROAD_NEPTUNE_STATE_PROPERTY
                {
                    if target.properties.get(key) != old_value.as_ref() {
                        return Err(IrError::InvalidRoad("stale Neptune receiver edit".into()));
                    }
                    if let Some(value) = new_value {
                        if !target
                            .properties
                            .contains_key(road::ROAD_SURFACE_STATE_PROPERTY)
                        {
                            return Err(IrError::InvalidRoad(
                                "Neptune receiver checkpoint requires road surface state".into(),
                            ));
                        }
                        road::validate_surface_checkpoint(value).map_err(IrError::InvalidRoad)?;
                    }
                }
                match new_value {
                    Some(val) => {
                        target.properties.insert(key.clone(), val.clone());
                    }
                    None => {
                        target.properties.remove(key);
                    }
                }
                Ok(())
            }
            Self::TuneFeelSpec { key, new_value, .. } => {
                match new_value {
                    Some(v) => {
                        scene.feel_overrides.insert(key.clone(), *v);
                    }
                    None => {
                        scene.feel_overrides.remove(key);
                    }
                }
                Ok(())
            }
            Self::RenameNode {
                node_id, new_name, ..
            } => {
                let target = scene
                    .nodes
                    .get_mut(node_id)
                    .ok_or(IrError::NodeNotFound(*node_id))?;
                target.name = new_name.clone();
                Ok(())
            }
            Self::ReparentNode {
                node_id,
                new_parent,
                ..
            } => {
                if !scene.nodes.contains_key(node_id) {
                    return Err(IrError::NodeNotFound(*node_id));
                }
                if let Some(parent_id) = new_parent
                    && !scene.nodes.contains_key(parent_id)
                {
                    return Err(IrError::NodeNotFound(*parent_id));
                }
                if scene.would_create_cycle(*node_id, *new_parent) {
                    return Err(IrError::InvalidHierarchyCycle(*node_id));
                }
                let target = scene
                    .nodes
                    .get_mut(node_id)
                    .ok_or(IrError::NodeNotFound(*node_id))?;
                target.parent = *new_parent;
                Ok(())
            }
            Self::ConnectSignal { connection } => {
                if !scene.nodes.contains_key(&connection.from_node) {
                    return Err(IrError::NodeNotFound(connection.from_node));
                }
                if !scene.nodes.contains_key(&connection.to_node) {
                    return Err(IrError::NodeNotFound(connection.to_node));
                }
                if scene.connections.contains(connection) {
                    return Err(IrError::ConnectionAlreadyExists(connection.clone()));
                }
                scene.connections.push(connection.clone());
                Ok(())
            }
            Self::DisconnectSignal { connection } => {
                let pos = scene
                    .connections
                    .iter()
                    .position(|c| c == connection)
                    .ok_or_else(|| IrError::ConnectionNotFound(connection.clone()))?;
                scene.connections.remove(pos);
                Ok(())
            }
            Self::SetGroups {
                node_id,
                new_groups,
                ..
            } => {
                let target = scene
                    .nodes
                    .get_mut(node_id)
                    .ok_or(IrError::NodeNotFound(*node_id))?;
                target.groups = new_groups.clone();
                Ok(())
            }
            Self::Batch { commands, .. } => {
                let mut staged = scene.clone();
                for sub_cmd in commands {
                    sub_cmd.apply(&mut staged)?;
                }
                *scene = staged;
                Ok(())
            }
        }
    }
}

/// Hotswappable physics contract allowing live A/B switching (e.g. Rapier vs. Skate 2 / Skate 3 port physics).
pub trait PhysicsBackend: Send + Sync + fmt::Debug {
    fn backend_id(&self) -> &'static str;
    fn step(&mut self, dt_seconds: f32);
}

/// Read-only BYO-ROM / Retail Game Archive VFS mount (`port://`) for `skate2-rust-port`-style projects.
pub trait PortArchiveMount: Send + Sync + fmt::Debug {
    fn scheme_prefix(&self) -> &str;
    fn list_entries(&self) -> Vec<String>;
    fn read_bytes(&self, virtual_path: &str) -> Result<Vec<u8>, String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_cave_source_requires_detach_before_deletion_or_output_conversion() {
        use rock_recipe::{
            RockFormation, RockOutput, RockPassageSpec, RockRecipe, RockRecipeBinding,
        };
        use terrain_recipe::{
            TerrainFeature, TerrainRecipe, TerrainRecipeBinding, TerrainRockCaveBindings,
        };

        let source = NodeId::new(1, 1).unwrap();
        let anchor = NodeId::new(2, 1).unwrap();
        let mut scene = IrScene::new("Bound tunnel");
        let recipe = RockRecipe {
            output: RockOutput::Tunnel,
            passages: vec![RockPassageSpec {
                waypoints_m: vec![[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                half_width_m: 0.7,
                headroom_m: 1.9,
                vault_rise_m: 0.2,
                flat_floor_allowance_m: 0.1,
            }],
            ..RockRecipe::preset(RockFormation::Limestone, 7.0, 3.0, 19)
        };
        RockRecipeBinding {
            recipe: recipe.clone(),
        }
        .insert_command(source, "Tunnel".into())
        .unwrap()
        .apply(&mut scene)
        .unwrap();
        let heights = road::RoadTerrain {
            width: 9,
            height: 9,
            origin_xz_m: [-4.0, -4.0],
            cell_size_m: 1.0,
            heights_m: vec![0.0; 81],
        };
        TerrainRecipeBinding {
            recipe: TerrainRecipe {
                features: vec![TerrainFeature::ProtectedPad {
                    id: "overlook".into(),
                    center_xz_m: [0.0, 3.0],
                    radius_m: 0.5,
                    elevation_m: 0.0,
                }],
                ..TerrainRecipe::default()
            },
            source: heights.clone(),
            terrain: heights,
            residual_m: None,
        }
        .insert_command(anchor, "Ridge".into())
        .unwrap()
        .apply(&mut scene)
        .unwrap();
        TerrainRockCaveBindings {
            caves: [(source, recipe.clone())].into(),
        }
        .update_command(&scene.nodes[&anchor])
        .unwrap()
        .apply(&mut scene)
        .unwrap();

        let before = scene.clone();
        let remove = EditorCommand::RemoveNode {
            node: scene.nodes[&source].clone(),
        };
        let convert = RockRecipeBinding {
            recipe: RockRecipe::default(),
        }
        .update_command(&scene.nodes[&source])
        .unwrap();
        let remove_recipe = EditorCommand::SetProperty {
            node_id: source,
            key: rock_recipe::ROCK_RECIPE_PROPERTY.into(),
            old_value: scene.nodes[&source]
                .properties
                .get(rock_recipe::ROCK_RECIPE_PROPERTY)
                .cloned(),
            new_value: None,
        };
        let cave_change = RockRecipeBinding {
            recipe: RockRecipe {
                output: RockOutput::Cave,
                ..recipe
            },
        }
        .update_command(&scene.nodes[&source])
        .unwrap();
        cave_change.apply(&mut scene).unwrap();
        cave_change.inverse().apply(&mut scene).unwrap();
        assert_eq!(scene, before);

        for edit in [remove, convert, remove_recipe] {
            assert!(
                edit.apply(&mut scene)
                    .unwrap_err()
                    .to_string()
                    .contains("detach the terrain cave")
            );
            assert_eq!(scene, before);
            let detach = TerrainRockCaveBindings::default()
                .update_command(&scene.nodes[&anchor])
                .unwrap();
            let batch = EditorCommand::Batch {
                label: "Detach and update cave source".into(),
                commands: vec![detach, edit],
            };
            batch.apply(&mut scene).unwrap();
            assert!(!is_bound_terrain_cave_source(&scene, source));
            batch.inverse().apply(&mut scene).unwrap();
            assert_eq!(scene, before);
        }
    }

    #[test]
    fn editor_commands_are_strictly_invertible() {
        let mut scene = IrScene::new("SanVanelonaPlaza");
        let initial = scene.clone();

        let root_id = NodeId::new(0, 1).expect("non-zero generation");
        let root_node = IrNode {
            id: root_id,
            name: "SkaterRoot".into(),
            class_name: "CharacterBody3D".into(),
            parent: None,
            instance_scene: None,
            properties: BTreeMap::new(),
            groups: vec!["players".into()],
        };

        let insert_cmd = EditorCommand::InsertNode { node: root_node };
        insert_cmd.apply(&mut scene).unwrap();

        let prop_cmd = EditorCommand::SetProperty {
            node_id: root_id,
            key: "max_speed".into(),
            old_value: None,
            new_value: Some(IrValue::F64(14.5)),
        };
        prop_cmd.apply(&mut scene).unwrap();

        let feel_cmd = EditorCommand::TuneFeelSpec {
            key: "ollie_pop_impulse".into(),
            old_value: None,
            new_value: Some(6.8),
        };
        feel_cmd.apply(&mut scene).unwrap();

        assert!(scene.to_fscn_string().contains("SkaterRoot"));
        assert_eq!(scene.feel_overrides.get("ollie_pop_impulse"), Some(&6.8));

        // Undo in reverse order must restore exact initial state
        feel_cmd.inverse().apply(&mut scene).unwrap();
        prop_cmd.inverse().apply(&mut scene).unwrap();
        insert_cmd.inverse().apply(&mut scene).unwrap();

        assert_eq!(scene, initial);
    }

    #[test]
    fn fscn_lossless_roundtrip_all_ir_value_types() {
        let mut scene = IrScene::new("ComprehensiveRoundTripTest");
        scene.feel_overrides.insert("gravity".into(), 9.81);
        scene.feel_overrides.insert("air_resistance".into(), 0.05);

        let root_id = NodeId::new(1, 1).unwrap();
        let child_id = NodeId::new(2, 1).unwrap();

        let mut root_props = BTreeMap::new();
        root_props.insert("nil_prop".into(), IrValue::Nil);
        root_props.insert("bool_true".into(), IrValue::Bool(true));
        root_props.insert("bool_false".into(), IrValue::Bool(false));
        root_props.insert("int_pos".into(), IrValue::I64(42));
        root_props.insert("int_neg".into(), IrValue::I64(-1337));
        root_props.insert("float_val".into(), IrValue::F64(123.456));
        root_props.insert(
            "escaped_str".into(),
            IrValue::String("hello \"world\"\nline2\ttab".into()),
        );
        root_props.insert("vec2_val".into(), IrValue::Vec2([1.5, -2.5]));
        root_props.insert("vec3_val".into(), IrValue::Vec3([0.0, 10.0, -5.25]));
        root_props.insert("quat_val".into(), IrValue::Quat([0.0, 0.7, 0.0, 0.7]));
        root_props.insert("color_val".into(), IrValue::Color([1.0, 0.5, 0.25, 0.8]));
        root_props.insert(
            "nodepath_val".into(),
            IrValue::NodePath("SkaterRoot/Camera3D".into()),
        );
        root_props.insert(
            "resourcepath_val".into(),
            IrValue::ResourcePath("res://models/skater.glb".into()),
        );

        let mut nested_map = BTreeMap::new();
        nested_map.insert("sub_bool".into(), IrValue::Bool(true));
        nested_map.insert("sub_vec3".into(), IrValue::Vec3([1.0, 2.0, 3.0]));
        nested_map.insert(
            "sub_arr".into(),
            IrValue::Array(vec![IrValue::I64(10), IrValue::Nil]),
        );

        root_props.insert(
            "array_val".into(),
            IrValue::Array(vec![
                IrValue::I64(1),
                IrValue::F64(2.5),
                IrValue::String("element".into()),
                IrValue::Map(nested_map.clone()),
            ]),
        );
        root_props.insert("map_val".into(), IrValue::Map(nested_map));

        let root_node = IrNode {
            id: root_id,
            name: "WorldRoot".into(),
            class_name: "Node3D".into(),
            parent: None,
            instance_scene: None,
            properties: root_props,
            groups: vec!["root_group".into(), "visible".into()],
        };

        let mut child_props = BTreeMap::new();
        child_props.insert("speed".into(), IrValue::F64(24.0));
        let child_node = IrNode {
            id: child_id,
            name: "InstancedHero".into(),
            class_name: "CharacterBody3D".into(),
            parent: Some(root_id),
            instance_scene: Some("res://prefabs/hero.fscn".into()),
            properties: child_props,
            groups: vec![],
        };

        scene.nodes.insert(root_id, root_node);
        scene.nodes.insert(child_id, child_node);

        scene.connections.push(SignalConnection {
            from_node: child_id,
            signal_name: "jumped".into(),
            to_node: root_id,
            method_name: "_on_hero_jumped".into(),
        });

        let serialized = scene.to_fscn_string();
        let parsed = IrScene::from_fscn_str(&serialized).expect("parse must succeed");

        assert_eq!(parsed, scene, "roundtrip scene must be identical");
    }

    #[test]
    fn hierarchy_cycle_detection() {
        let mut scene = IrScene::new("CycleTest");
        let n1 = NodeId::new(1, 1).unwrap();
        let n2 = NodeId::new(2, 1).unwrap();
        let n3 = NodeId::new(3, 1).unwrap();

        // Tree: n1 -> n2 -> n3
        scene.nodes.insert(
            n1,
            IrNode {
                id: n1,
                name: "Node1".into(),
                class_name: "Node".into(),
                parent: None,
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: vec![],
            },
        );
        scene.nodes.insert(
            n2,
            IrNode {
                id: n2,
                name: "Node2".into(),
                class_name: "Node".into(),
                parent: Some(n1),
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: vec![],
            },
        );
        scene.nodes.insert(
            n3,
            IrNode {
                id: n3,
                name: "Node3".into(),
                class_name: "Node".into(),
                parent: Some(n2),
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: vec![],
            },
        );

        assert_eq!(scene.ancestors_of(n3), vec![n2, n1]);
        assert_eq!(scene.ancestors_of(n2), vec![n1]);
        assert_eq!(scene.ancestors_of(n1), Vec::<NodeId>::new());

        // Self parent is cycle
        assert!(scene.would_create_cycle(n1, Some(n1)));
        // Making n1 child of n3 creates a cycle (n1 -> n2 -> n3 -> n1)
        assert!(scene.would_create_cycle(n1, Some(n3)));
        // Making n1 child of n2 creates a cycle (n1 -> n2 -> n1)
        assert!(scene.would_create_cycle(n1, Some(n2)));
        // Making n3 child of n1 is safe
        assert!(!scene.would_create_cycle(n3, Some(n1)));
        // Making root has no cycle
        assert!(!scene.would_create_cycle(n3, None));
    }

    #[test]
    fn serde_json_derives_work() {
        let node_id = NodeId::new(42, 7).unwrap();
        let json = serde_json::to_string(&node_id).unwrap();
        let deserialized: NodeId = serde_json::from_str(&json).unwrap();
        assert_eq!(node_id, deserialized);

        let mut scene = IrScene::new("SerdeJsonScene");
        scene.feel_overrides.insert("tuning".into(), 1.0);
        let scene_json = serde_json::to_string(&scene).unwrap();
        let scene_deser: IrScene = serde_json::from_str(&scene_json).unwrap();
        assert_eq!(scene, scene_deser);
    }

    #[test]
    fn builtin_catalog_covers_48_plus_classes_and_inheritance() {
        let catalog = builtin_node_catalog();
        assert!(
            catalog.len() >= 48,
            "expected at least 48 classes, got {}",
            catalog.len()
        );

        // Check essential Godot 4 classes exist
        assert!(catalog.contains_key("Node"));
        assert!(catalog.contains_key("Node2D"));
        assert!(catalog.contains_key("CharacterBody2D"));
        assert!(catalog.contains_key("Node3D"));
        assert!(catalog.contains_key("CharacterBody3D"));
        assert!(catalog.contains_key("Control"));
        assert!(catalog.contains_key("Button"));
        assert!(catalog.contains_key("AnimationPlayer"));
        assert!(catalog.contains_key("AudioStreamPlayer3D"));

        // Check inheritance chains
        assert!(is_subclass_of("CharacterBody3D", "Node3D"));
        assert!(is_subclass_of("CharacterBody3D", "Node"));
        assert!(is_subclass_of("Button", "Control"));
        assert!(is_subclass_of("CheckBox", "Control"));
        assert!(!is_subclass_of("Node3D", "Node2D"));

        // Check signals
        let button_spec = get_node_class("Button").unwrap();
        assert!(
            button_spec
                .built_in_signals
                .iter()
                .any(|s| s.name == "pressed")
        );

        // Check badge colors
        assert_eq!(NodeCategory::Node3D.badge_color(), [0.95, 0.45, 0.40, 1.0]);
    }

    #[test]
    fn input_map_and_project_settings_roundtrip() {
        let mut settings = ProjectSettingsIr::default_project("SanVanelona");
        settings.physics_ticks_per_second = 120;
        settings
            .input_map
            .bind("special_trick", InputBinding::key("F"));
        settings
            .input_map
            .bind("special_trick", InputBinding::joy_button(4));

        let toml_str = settings.to_toml_string();
        let parsed =
            ProjectSettingsIr::from_toml_str(&toml_str).expect("parse toml project settings");

        assert_eq!(parsed.name, "SanVanelona");
        assert_eq!(parsed.physics_ticks_per_second, 120);
        assert_eq!(parsed.input_map.bindings_for("special_trick").len(), 2);
        assert_eq!(
            parsed.input_map.bindings_for("special_trick")[0],
            InputBinding::Key {
                keycode: "F".into()
            }
        );
    }
}
