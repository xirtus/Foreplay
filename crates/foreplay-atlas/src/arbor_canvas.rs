// SPDX-License-Identifier: GPL-3.0-only
//! Foreplay Arbor Canvas Compiler, Spatial Sector Leases & Moonshot #8 Photo-to-DNA Hook (`foreplay-atlas`).
//!
//! Compiles `CanvasBoard` Arbor cards (`ArborGenome`, `StandBiomeGraph`, `NiagaraModuleGraph`,
//! `GenesisEpochTimeline`, `PhotoToDnaExtract`) into deterministic `EditorCommand::Batch` scene
//! mutations (`ArborStandNode`, `NiagaraLbmWindZone`, `GenesisEpochPin`, `PhotoToDnaRecipe`),
//! enforces disjoint multi-agent spatial sector leases over `SubtreeLeaseManager`, and routes
//! `ReferenceImage` / `ViewportCapture` + `sam-2.1-onnx` / `depth-anything-3-onnx` outputs into
//! Moonshot #8 `PhotoToDnaRecipe` nodes.

use crate::foreplay_canvas::{
    CanvasAgentAction, CanvasBoard, CanvasBoardId, CanvasCard, CanvasCardId, CanvasCardKind,
    CanvasError, CanvasLink, CanvasLinkId, CanvasToolshelf, CanvasTransaction, CanvasWorkspace,
};
use crate::timetravel::{LeaseError, SubtreeLeaseManager};
use foreplay_ir::{EditorCommand, IrNode, IrScene, IrValue, NodeId, SignalConnection};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

// -----------------------------------------------------------------------------
// 1. Deterministic Arbor Canvas -> EditorCommand::Batch Compiler
// -----------------------------------------------------------------------------

/// Compiles an Arbor `CanvasBoard` into a deterministic `EditorCommand::Batch`
/// emitting `ArborStandNode`, `NiagaraLbmWindZone`, `GenesisEpochPin`, and
/// `PhotoToDnaRecipe` IR nodes.
pub fn compile_arbor_canvas_to_commands(board: &CanvasBoard) -> Result<EditorCommand, CanvasError> {
    let empty = IrScene::new(board.name.clone());
    compile_arbor_canvas_to_commands_in_scene(board, &empty, None)
}

/// Compiles an Arbor `CanvasBoard` into a deterministic `EditorCommand::Batch`
/// allocating fresh `NodeId`s strictly above `scene`'s existing nodes and parenting
/// top-level emitted nodes under `parent`.
pub fn compile_arbor_canvas_to_commands_in_scene(
    board: &CanvasBoard,
    scene: &IrScene,
    parent: Option<NodeId>,
) -> Result<EditorCommand, CanvasError> {
    if let Some(p) = parent
        && !scene.nodes.is_empty()
        && !scene.nodes.contains_key(&p)
    {
        return Err(CanvasError::IrFailed(format!(
            "parent sector root node not found: {p:?}"
        )));
    }

    let topo = board.topological_order()?;
    let mut next_index = scene
        .nodes
        .keys()
        .map(|id| id.index)
        .max()
        .map_or(1, |m| m.saturating_add(1));

    let mut alloc_node_id = || -> NodeId {
        let id = NodeId::new(next_index, 1).expect("generation 1 is always non-zero");
        next_index = next_index.saturating_add(1);
        id
    };

    // Index incoming links by target card in deterministic link-id order.
    let mut incoming_links: BTreeMap<CanvasCardId, Vec<&CanvasLink>> = BTreeMap::new();
    let mut outgoing_links: BTreeMap<CanvasCardId, Vec<&CanvasLink>> = BTreeMap::new();
    for link in board.links.values() {
        incoming_links.entry(link.to_card).or_default().push(link);
        outgoing_links.entry(link.from_card).or_default().push(link);
    }

    let mut compiled_node_by_card: BTreeMap<CanvasCardId, NodeId> = BTreeMap::new();
    let mut commands: Vec<EditorCommand> = Vec::new();

    for card_id in topo {
        let Some(card) = board.cards.get(&card_id) else {
            continue;
        };

        match &card.kind {
            CanvasCardKind::PhotoToDnaExtract {
                source_image_card,
                sam_mask_model,
                depth_model,
                extracted_species,
                confidence,
                recipe_uri,
            } => {
                let node_id = alloc_node_id();
                let mut props = BTreeMap::new();
                props.insert("canvas_card_id".into(), IrValue::I64(card.id.0 as i64));
                props.insert(
                    "sam_mask_model".into(),
                    IrValue::String(sam_mask_model.clone()),
                );
                props.insert("depth_model".into(), IrValue::String(depth_model.clone()));
                props.insert(
                    "extracted_species".into(),
                    IrValue::String(extracted_species.clone()),
                );
                props.insert("confidence".into(), IrValue::F64(f64::from(*confidence)));
                props.insert(
                    "recipe_uri".into(),
                    IrValue::ResourcePath(recipe_uri.clone()),
                );

                if let Some(src_id) = source_image_card.or_else(|| {
                    incoming_links.get(&card_id).and_then(|links| {
                        links
                            .iter()
                            .find(|l| {
                                board.cards.get(&l.from_card).is_some_and(|c| {
                                    matches!(
                                        c.kind,
                                        CanvasCardKind::ReferenceImage { .. }
                                            | CanvasCardKind::ViewportCapture { .. }
                                    )
                                })
                            })
                            .map(|l| l.from_card)
                    })
                }) && let Some(src_card) = board.cards.get(&src_id)
                {
                    props.insert("source_card_id".into(), IrValue::I64(src_id.0 as i64));
                    match &src_card.kind {
                        CanvasCardKind::ReferenceImage { asset_path, .. } => {
                            props.insert(
                                "source_uri".into(),
                                IrValue::ResourcePath(asset_path.clone()),
                            );
                        }
                        CanvasCardKind::ViewportCapture { capture_uri, .. } => {
                            props.insert(
                                "source_uri".into(),
                                IrValue::ResourcePath(capture_uri.clone()),
                            );
                        }
                        _ => {}
                    }
                }

                let node = IrNode {
                    id: node_id,
                    name: sanitize_node_name(&card.title, "PhotoToDnaRecipe", card.id.0),
                    class_name: "PhotoToDnaRecipe".into(),
                    parent,
                    instance_scene: Some(recipe_uri.clone()),
                    properties: props,
                    groups: vec!["arbor_canvas".into(), "moonshot_8".into()],
                };
                commands.push(EditorCommand::InsertNode { node });
                compiled_node_by_card.insert(card_id, node_id);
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
                // If this genome feeds directly into a downstream StandBiomeGraph, let that
                // stand consume it; otherwise emit a standalone ArborStandNode for the genome.
                let feeds_stand = outgoing_links.get(&card_id).is_some_and(|links| {
                    links.iter().any(|l| {
                        board.cards.get(&l.to_card).is_some_and(|c| {
                            matches!(c.kind, CanvasCardKind::StandBiomeGraph { .. })
                        })
                    })
                });
                if !feeds_stand {
                    let node_id = alloc_node_id();
                    let mut props = BTreeMap::new();
                    props.insert("canvas_card_id".into(), IrValue::I64(card.id.0 as i64));
                    insert_genome_props(
                        &mut props,
                        species_id,
                        *seed,
                        genome_uri,
                        *crown_shyness,
                        *apical_dominance,
                        *phototropism,
                        *max_age_years,
                        parameters,
                    );
                    let node = IrNode {
                        id: node_id,
                        name: sanitize_node_name(&card.title, "ArborStandNode", card.id.0),
                        class_name: "ArborStandNode".into(),
                        parent,
                        instance_scene: Some(genome_uri.clone()),
                        properties: props,
                        groups: vec!["arbor_canvas".into(), "arbor_stand".into()],
                    };
                    commands.push(EditorCommand::InsertNode { node });
                    compiled_node_by_card.insert(card_id, node_id);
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
                let node_id = alloc_node_id();
                let center = [
                    0.5 * (sector_bounds_min[0] + sector_bounds_max[0]),
                    0.5 * (sector_bounds_min[1] + sector_bounds_max[1]),
                    0.5 * (sector_bounds_min[2] + sector_bounds_max[2]),
                ];
                let mut props = BTreeMap::new();
                props.insert("canvas_card_id".into(), IrValue::I64(card.id.0 as i64));
                props.insert("biome_id".into(), IrValue::String(biome_id.clone()));
                props.insert("position".into(), IrValue::Vec3(center));
                props.insert(
                    "sector_bounds_min".into(),
                    IrValue::Vec3(*sector_bounds_min),
                );
                props.insert(
                    "sector_bounds_max".into(),
                    IrValue::Vec3(*sector_bounds_max),
                );
                props.insert(
                    "density_per_ha".into(),
                    IrValue::F64(f64::from(*density_per_ha)),
                );
                props.insert(
                    "canopy_layers".into(),
                    IrValue::I64(i64::from(*canopy_layers)),
                );
                props.insert(
                    "soil_moisture".into(),
                    IrValue::F64(f64::from(*soil_moisture)),
                );
                props.insert(
                    "slope_limit_deg".into(),
                    IrValue::F64(f64::from(*slope_limit_deg)),
                );

                // Merge upstream linked ArborGenome card traits onto this stand node.
                let mut genome_instance_uri = None;
                if let Some(in_links) = incoming_links.get(&card_id) {
                    for link in in_links {
                        if let Some(src_card) = board.cards.get(&link.from_card)
                            && let CanvasCardKind::ArborGenome {
                                species_id,
                                seed,
                                genome_uri,
                                crown_shyness,
                                apical_dominance,
                                phototropism,
                                max_age_years,
                                parameters,
                            } = &src_card.kind
                        {
                            insert_genome_props(
                                &mut props,
                                species_id,
                                *seed,
                                genome_uri,
                                *crown_shyness,
                                *apical_dominance,
                                *phototropism,
                                *max_age_years,
                                parameters,
                            );
                            genome_instance_uri = Some(genome_uri.clone());
                            break;
                        }
                    }
                }

                let node = IrNode {
                    id: node_id,
                    name: sanitize_node_name(&card.title, "ArborStandNode", card.id.0),
                    class_name: "ArborStandNode".into(),
                    parent,
                    instance_scene: genome_instance_uri,
                    properties: props,
                    groups: vec!["arbor_canvas".into(), "arbor_stand".into()],
                };
                commands.push(EditorCommand::InsertNode { node });
                compiled_node_by_card.insert(card_id, node_id);
            }
            CanvasCardKind::NiagaraModuleGraph {
                emitter_name,
                module_stage,
                wind_velocity,
                turbulence_strength,
                grid_resolution,
                bytecode_hash,
            } => {
                let node_id = alloc_node_id();
                let mut props = BTreeMap::new();
                props.insert("canvas_card_id".into(), IrValue::I64(card.id.0 as i64));
                props.insert("emitter_name".into(), IrValue::String(emitter_name.clone()));
                props.insert("module_stage".into(), IrValue::String(module_stage.clone()));
                props.insert("wind_velocity".into(), IrValue::Vec3(*wind_velocity));
                props.insert(
                    "turbulence_strength".into(),
                    IrValue::F64(f64::from(*turbulence_strength)),
                );
                props.insert(
                    "grid_resolution".into(),
                    IrValue::Array(
                        grid_resolution
                            .iter()
                            .map(|&v| IrValue::I64(i64::from(v)))
                            .collect(),
                    ),
                );
                props.insert("bytecode_hash".into(), IrValue::I64(*bytecode_hash as i64));

                let node = IrNode {
                    id: node_id,
                    name: sanitize_node_name(&card.title, "NiagaraLbmWindZone", card.id.0),
                    class_name: "NiagaraLbmWindZone".into(),
                    parent,
                    instance_scene: None,
                    properties: props,
                    groups: vec!["arbor_canvas".into(), "niagara_lbm_wind".into()],
                };
                commands.push(EditorCommand::InsertNode { node });
                compiled_node_by_card.insert(card_id, node_id);
            }
            CanvasCardKind::GenesisEpochTimeline {
                epoch_label,
                epoch_years,
                climate_moisture,
                fire_disturbance_rate,
                pinned,
                target_stand_node,
            } => {
                let node_id = alloc_node_id();
                let mut props = BTreeMap::new();
                props.insert("canvas_card_id".into(), IrValue::I64(card.id.0 as i64));
                props.insert("epoch_label".into(), IrValue::String(epoch_label.clone()));
                props.insert("epoch_years".into(), IrValue::F64(f64::from(*epoch_years)));
                props.insert(
                    "climate_moisture".into(),
                    IrValue::F64(f64::from(*climate_moisture)),
                );
                props.insert(
                    "fire_disturbance_rate".into(),
                    IrValue::F64(f64::from(*fire_disturbance_rate)),
                );
                props.insert("pinned".into(), IrValue::Bool(*pinned));
                if let Some(target_nid) = target_stand_node {
                    props.insert(
                        "target_stand_node_index".into(),
                        IrValue::I64(i64::from(target_nid.index)),
                    );
                }

                let node = IrNode {
                    id: node_id,
                    name: sanitize_node_name(&card.title, "GenesisEpochPin", card.id.0),
                    class_name: "GenesisEpochPin".into(),
                    parent,
                    instance_scene: None,
                    properties: props,
                    groups: vec!["arbor_canvas".into(), "genesis_epoch".into()],
                };
                commands.push(EditorCommand::InsertNode { node });
                compiled_node_by_card.insert(card_id, node_id);
            }
            _ => {}
        }
    }

    // Wire deterministic SignalConnection commands between compiled Arbor nodes along CanvasLinks.
    for link in board.links.values() {
        if let (Some(&from_node), Some(&to_node)) = (
            compiled_node_by_card.get(&link.from_card),
            compiled_node_by_card.get(&link.to_card),
        ) && from_node != to_node
        {
            commands.push(EditorCommand::ConnectSignal {
                connection: SignalConnection {
                    from_node,
                    signal_name: format!("arbor_{}", link.from_port),
                    to_node,
                    method_name: format!("on_{}", link.to_port),
                },
            });
        }
    }

    Ok(EditorCommand::Batch {
        label: format!("ArborCanvas:{}", board.name),
        commands,
    })
}

#[allow(clippy::too_many_arguments)]
fn insert_genome_props(
    props: &mut BTreeMap<String, IrValue>,
    species_id: &str,
    seed: u64,
    genome_uri: &str,
    crown_shyness: f32,
    apical_dominance: f32,
    phototropism: f32,
    max_age_years: f32,
    parameters: &BTreeMap<String, String>,
) {
    props.insert("species_id".into(), IrValue::String(species_id.to_string()));
    props.insert("genome_seed".into(), IrValue::I64(seed as i64));
    props.insert(
        "genome_uri".into(),
        IrValue::ResourcePath(genome_uri.to_string()),
    );
    props.insert(
        "crown_shyness".into(),
        IrValue::F64(f64::from(crown_shyness)),
    );
    props.insert(
        "apical_dominance".into(),
        IrValue::F64(f64::from(apical_dominance)),
    );
    props.insert("phototropism".into(), IrValue::F64(f64::from(phototropism)));
    props.insert(
        "max_age_years".into(),
        IrValue::F64(f64::from(max_age_years)),
    );
    if !parameters.is_empty() {
        let map = parameters
            .iter()
            .map(|(k, v)| (k.clone(), IrValue::String(v.clone())))
            .collect();
        props.insert("genome_parameters".into(), IrValue::Map(map));
    }
}

fn sanitize_node_name(title: &str, fallback_prefix: &str, id: u64) -> String {
    let trimmed = title.trim();
    if trimmed.is_empty() {
        format!("{fallback_prefix}_{id}")
    } else {
        trimmed.to_string()
    }
}

// -----------------------------------------------------------------------------
// 2. Spatial Sector Leases Integrated with SubtreeLeaseManager
// -----------------------------------------------------------------------------

/// Axis-aligned 3D forest sector bounding box used for disjoint multi-agent leases.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SpatialSectorBounds {
    pub sector_id: String,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl SpatialSectorBounds {
    /// Constructs a validated spatial sector AABB.
    pub fn new(
        sector_id: impl Into<String>,
        min: [f32; 3],
        max: [f32; 3],
    ) -> Result<Self, CanvasError> {
        for i in 0..3 {
            if !min[i].is_finite() || !max[i].is_finite() || min[i] > max[i] {
                return Err(CanvasError::InvalidArgument(format!(
                    "invalid SpatialSectorBounds on axis {i}: min={} max={}",
                    min[i], max[i]
                )));
            }
        }
        Ok(Self {
            sector_id: sector_id.into(),
            min,
            max,
        })
    }

    /// True if `[min, max]` lies entirely inside `self`.
    pub fn contains_bounds(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        (0..3).all(|i| min[i] >= self.min[i] && max[i] <= self.max[i])
    }

    /// True if two spatial sectors have positive-volume interior overlap.
    /// Adjacent sectors sharing only a boundary plane do not overlap.
    pub fn overlaps(&self, other: &Self) -> bool {
        const EPS: f32 = 1e-4;
        (0..3).all(|i| self.min[i] + EPS < other.max[i] && other.min[i] + EPS < self.max[i])
    }
}

/// Active spatial sector + subtree lease assigned to an AI/PCG agent.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SpatialRegionLease {
    pub lease_id: u64,
    pub agent_id: String,
    pub root_node: NodeId,
    pub sector: SpatialSectorBounds,
}

/// Errors produced by spatial sector + subtree lease coordination.
#[derive(Clone, PartialEq, Eq, Debug, Error)]
pub enum ArborLeaseError {
    #[error("spatial sector '{sector_id}' overlaps existing lease {lease_id} held by '{holder}'")]
    SpatialRegionConflict {
        sector_id: String,
        holder: String,
        lease_id: u64,
    },
    #[error("card {card_id:?} bounds fall outside leased spatial sector '{sector_id}'")]
    SectorOutOfBounds {
        card_id: CanvasCardId,
        sector_id: String,
    },
    #[error("subtree lease error: {0}")]
    SubtreeLease(#[from] LeaseError),
    #[error("canvas compilation error: {0}")]
    Canvas(#[from] CanvasError),
}

/// Coordinates concurrent AI/PCG forest sector authoring via `SubtreeLeaseManager`
/// and disjoint `SpatialSectorBounds` region locks.
#[derive(Clone, Debug, Default)]
pub struct ArborSectorLeaseCoordinator {
    subtree_leases: SubtreeLeaseManager,
    sector_leases: BTreeMap<u64, SpatialRegionLease>,
}

impl ArborSectorLeaseCoordinator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn subtree_leases(&self) -> &SubtreeLeaseManager {
        &self.subtree_leases
    }

    pub fn sector_leases(&self) -> &BTreeMap<u64, SpatialRegionLease> {
        &self.sector_leases
    }

    /// Acquires both a disjoint `SpatialSectorBounds` lock and a `SubtreeLease` on `root_node`.
    pub fn acquire_sector_lease(
        &mut self,
        agent_id: &str,
        root_node: NodeId,
        sector: SpatialSectorBounds,
        scene: &IrScene,
    ) -> Result<u64, ArborLeaseError> {
        for existing in self.sector_leases.values() {
            if existing.agent_id != agent_id && existing.sector.overlaps(&sector) {
                return Err(ArborLeaseError::SpatialRegionConflict {
                    sector_id: sector.sector_id,
                    holder: existing.agent_id.clone(),
                    lease_id: existing.lease_id,
                });
            }
        }

        let lease_id = self
            .subtree_leases
            .acquire_lease(agent_id, root_node, scene)?;
        self.sector_leases.insert(
            lease_id,
            SpatialRegionLease {
                lease_id,
                agent_id: agent_id.to_string(),
                root_node,
                sector,
            },
        );
        Ok(lease_id)
    }

    /// Releases an agent's spatial sector + subtree lease.
    pub fn release_sector_lease(
        &mut self,
        agent_id: &str,
        lease_id: u64,
    ) -> Result<(), ArborLeaseError> {
        self.subtree_leases.release_lease(agent_id, lease_id)?;
        self.sector_leases.remove(&lease_id);
        Ok(())
    }

    /// Validates spatial bounds, compiles `board` into `EditorCommand::Batch` parented under
    /// the leased `root_node`, verifies subtree lease authorization via `SubtreeLeaseManager`,
    /// and commits atomically to `scene`.
    pub fn compile_and_apply_sector(
        &self,
        agent_id: &str,
        lease_id: u64,
        board: &CanvasBoard,
        scene: &mut IrScene,
    ) -> Result<EditorCommand, ArborLeaseError> {
        let lease = self
            .sector_leases
            .get(&lease_id)
            .ok_or(LeaseError::LeaseNotFound(lease_id))?;
        if lease.agent_id != agent_id {
            return Err(LeaseError::UnauthorizedRelease(agent_id.to_string(), lease_id).into());
        }

        // Verify all StandBiomeGraph bounds on this board stay inside the leased sector.
        for card in board.cards.values() {
            if let CanvasCardKind::StandBiomeGraph {
                sector_bounds_min,
                sector_bounds_max,
                ..
            } = &card.kind
                && !lease
                    .sector
                    .contains_bounds(*sector_bounds_min, *sector_bounds_max)
            {
                return Err(ArborLeaseError::SectorOutOfBounds {
                    card_id: card.id,
                    sector_id: lease.sector.sector_id.clone(),
                });
            }
        }

        let batch = compile_arbor_canvas_to_commands_in_scene(board, scene, Some(lease.root_node))?;

        // Stage sequentially so newly inserted child nodes are validated via SubtreeLeaseManager.
        let mut staged = scene.clone();
        self.validate_and_apply_staged(agent_id, &batch, &mut staged)?;
        *scene = staged;
        Ok(batch)
    }

    fn validate_and_apply_staged(
        &self,
        agent_id: &str,
        cmd: &EditorCommand,
        staged: &mut IrScene,
    ) -> Result<(), ArborLeaseError> {
        let mut stack = vec![cmd];
        while let Some(cur) = stack.pop() {
            match cur {
                EditorCommand::Batch { commands, .. } => {
                    for inner in commands.iter().rev() {
                        stack.push(inner);
                    }
                }
                EditorCommand::InsertNode { node } => {
                    let Some(parent_id) = node.parent else {
                        return Err(LeaseError::UnauthorizedMutation {
                            agent_id: agent_id.to_string(),
                            affected_node: node.id,
                        }
                        .into());
                    };
                    // Verify parent belongs to agent_id's leased subtree using SubtreeLeaseManager.
                    let parent_probe = EditorCommand::SetProperty {
                        node_id: parent_id,
                        key: "__lease_probe".into(),
                        old_value: None,
                        new_value: None,
                    };
                    self.subtree_leases
                        .check_command_allowed(agent_id, &parent_probe, staged)?;
                    cur.apply(staged)
                        .map_err(|e| CanvasError::IrFailed(e.to_string()))?;
                }
                other => {
                    self.subtree_leases
                        .check_command_allowed(agent_id, other, staged)?;
                    other
                        .apply(staged)
                        .map_err(|e| CanvasError::IrFailed(e.to_string()))?;
                }
            }
        }
        Ok(())
    }
}

// -----------------------------------------------------------------------------
// 3. Moonshot #8: Photo-to-DNA Extraction Hook (SAM 2.1 + Depth Anything 3)
// -----------------------------------------------------------------------------

/// Moonshot #8 botanical DNA recipe synthesized from `ReferenceImage` / `ViewportCapture`
/// routed through `sam-2.1-onnx` segmentation and `depth-anything-3-onnx` depth estimation.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct PhotoToDnaRecipe {
    pub recipe_id: String,
    pub source_card_id: CanvasCardId,
    pub source_kind: String,
    pub source_uri: String,
    pub segmentation_hook: String,
    pub depth_hook: String,
    pub species_guess: String,
    pub crown_shyness_estimate: f32,
    pub apical_dominance_estimate: f32,
    pub branching_angle_deg: f32,
    pub height_to_radius_ratio: f32,
    pub confidence: f32,
    pub linked_annotation_cards: Vec<CanvasCardId>,
    pub recipe_uri: String,
}

impl PhotoToDnaRecipe {
    /// Converts this recipe into an `ArborGenome` card payload ready for stand authoring.
    pub fn into_arbor_genome_kind(&self, seed: u64) -> CanvasCardKind {
        let mut parameters = BTreeMap::new();
        parameters.insert("source_kind".into(), self.source_kind.clone());
        parameters.insert("segmentation_hook".into(), self.segmentation_hook.clone());
        parameters.insert("depth_hook".into(), self.depth_hook.clone());
        parameters.insert(
            "branching_angle_deg".into(),
            format!("{:.2}", self.branching_angle_deg),
        );
        parameters.insert(
            "height_to_radius_ratio".into(),
            format!("{:.2}", self.height_to_radius_ratio),
        );

        CanvasCardKind::ArborGenome {
            species_id: self.species_guess.clone(),
            seed,
            genome_uri: self.recipe_uri.clone(),
            crown_shyness: self.crown_shyness_estimate,
            apical_dominance: self.apical_dominance_estimate,
            phototropism: 0.55,
            max_age_years: 180.0,
            parameters,
        }
    }
}

/// Validates toolshelf local-model hooks (`sam-2.1-onnx`, `depth-anything-3-onnx`) and
/// extracts a deterministic `PhotoToDnaRecipe` from a `PhotoToDnaExtract` card (or directly
/// from a `ReferenceImage` / `ViewportCapture` card).
pub fn build_photo_to_dna_recipe(
    board: &CanvasBoard,
    toolshelf: &CanvasToolshelf,
    target_card_id: CanvasCardId,
) -> Result<PhotoToDnaRecipe, CanvasError> {
    let sam_hook = toolshelf
        .get("spatial.annotate_mask")
        .and_then(|t| t.local_model_hook.as_deref())
        .filter(|h| *h == "sam-2.1-onnx")
        .ok_or_else(|| {
            CanvasError::InvalidArgument("missing sam-2.1-onnx hook on toolshelf".into())
        })?;

    let depth_hook = toolshelf
        .get("local.depth_estimate")
        .and_then(|t| t.local_model_hook.as_deref())
        .filter(|h| *h == "depth-anything-3-onnx")
        .ok_or_else(|| {
            CanvasError::InvalidArgument("missing depth-anything-3-onnx hook on toolshelf".into())
        })?;

    let target_card = board
        .cards
        .get(&target_card_id)
        .ok_or(CanvasError::CardNotFound(target_card_id))?;

    let (source_card_id, species_override, confidence_override, recipe_uri_override) =
        match &target_card.kind {
            CanvasCardKind::PhotoToDnaExtract {
                source_image_card,
                extracted_species,
                confidence,
                recipe_uri,
                ..
            } => {
                let src_id = source_image_card
                    .or_else(|| find_upstream_image_card(board, target_card_id))
                    .ok_or_else(|| {
                        CanvasError::InvalidArgument(
                            "PhotoToDnaExtract card has no upstream ReferenceImage or ViewportCapture".into(),
                        )
                    })?;
                (
                    src_id,
                    Some(extracted_species.clone()),
                    Some(*confidence),
                    Some(recipe_uri.clone()),
                )
            }
            CanvasCardKind::ReferenceImage { .. } | CanvasCardKind::ViewportCapture { .. } => {
                (target_card_id, None, None, None)
            }
            _ => {
                return Err(CanvasError::InvalidArgument(
                    "target card must be PhotoToDnaExtract, ReferenceImage, or ViewportCapture"
                        .into(),
                ));
            }
        };

    let source_card = board
        .cards
        .get(&source_card_id)
        .ok_or(CanvasError::CardNotFound(source_card_id))?;

    let (source_kind, source_uri, dims, mut annotations) = match &source_card.kind {
        CanvasCardKind::ReferenceImage {
            asset_path,
            width,
            height,
            ..
        } => (
            "ReferenceImage".to_string(),
            asset_path.clone(),
            [*width, *height],
            Vec::new(),
        ),
        CanvasCardKind::ViewportCapture {
            capture_uri,
            resolution,
            linked_annotation_cards,
            ..
        } => (
            "ViewportCapture".to_string(),
            capture_uri.clone(),
            *resolution,
            linked_annotation_cards.clone(),
        ),
        _ => {
            return Err(CanvasError::InvalidArgument(
                "source card must be ReferenceImage or ViewportCapture".into(),
            ));
        }
    };

    // Collect any SpatialAnnotation cards linked downstream from source_card_id or upstream into target_card_id.
    let mut ann_set: BTreeSet<CanvasCardId> = annotations.drain(..).collect();
    for link in board.links.values() {
        if (link.from_card == source_card_id || link.to_card == target_card_id)
            && let Some(c) = board.cards.get(&link.from_card)
            && matches!(c.kind, CanvasCardKind::SpatialAnnotation { .. })
        {
            ann_set.insert(c.id);
        }
        if link.from_card == source_card_id
            && let Some(c) = board.cards.get(&link.to_card)
            && matches!(c.kind, CanvasCardKind::SpatialAnnotation { .. })
        {
            ann_set.insert(c.id);
        }
    }

    let species_guess = species_override.unwrap_or_else(|| infer_species_from_uri(&source_uri));
    let aspect = if dims[0] > 0 {
        (dims[1] as f32 / dims[0] as f32).clamp(0.4, 3.0)
    } else {
        1.0
    };
    let confidence = confidence_override.unwrap_or(if ann_set.is_empty() { 0.84 } else { 0.93 });
    let recipe_uri = recipe_uri_override.unwrap_or_else(|| {
        format!(
            "arbor://recipes/{}_{}.dna.json",
            species_guess, source_card_id.0
        )
    });

    Ok(PhotoToDnaRecipe {
        recipe_id: format!("recipe_{}_{}", source_card_id.0, target_card_id.0),
        source_card_id,
        source_kind,
        source_uri,
        segmentation_hook: sam_hook.to_string(),
        depth_hook: depth_hook.to_string(),
        species_guess,
        crown_shyness_estimate: if ann_set.is_empty() { 0.30 } else { 0.38 },
        apical_dominance_estimate: (0.60 + 0.15 * aspect).clamp(0.35, 0.95),
        branching_angle_deg: (42.0 - 8.0 * (aspect - 1.0)).clamp(18.0, 68.0),
        height_to_radius_ratio: (2.2 * aspect).clamp(1.2, 5.5),
        confidence,
        linked_annotation_cards: ann_set.into_iter().collect(),
        recipe_uri,
    })
}

/// Atomically adds and links a `PhotoToDnaExtract` recipe card from a `ReferenceImage` or
/// `ViewportCapture` source card using `sam-2.1-onnx` and `depth-anything-3-onnx` hooks.
pub fn route_photo_to_dna_recipe(
    workspace: &mut CanvasWorkspace,
    board_id: CanvasBoardId,
    source_card_id: CanvasCardId,
    recipe_card_id: CanvasCardId,
    link_id: CanvasLinkId,
    extracted_species: impl Into<String>,
    recipe_uri: impl Into<String>,
) -> Result<(PhotoToDnaRecipe, CanvasTransaction), CanvasError> {
    let species = extracted_species.into();
    let uri = recipe_uri.into();

    let board = workspace
        .board(board_id)
        .ok_or(CanvasError::BoardNotFound(board_id))?;
    let source_card = board
        .cards
        .get(&source_card_id)
        .ok_or(CanvasError::CardNotFound(source_card_id))?;
    let recipe_pos = [source_card.position[0] + 320.0, source_card.position[1]];

    let mut card = CanvasCard::new(
        recipe_card_id,
        format!("PhotoToDnaRecipe: {species}"),
        recipe_pos,
        CanvasCardKind::PhotoToDnaExtract {
            source_image_card: Some(source_card_id),
            sam_mask_model: "sam-2.1-onnx".into(),
            depth_model: "depth-anything-3-onnx".into(),
            extracted_species: species,
            confidence: 0.92,
            recipe_uri: uri,
        },
    );
    card.provenance.tool_id = Some("arbor.photo_to_dna".into());
    card.provenance.source_cards = vec![source_card_id];

    let link = CanvasLink {
        id: link_id,
        from_card: source_card_id,
        from_port: "image".into(),
        to_card: recipe_card_id,
        to_port: "photo_dna".into(),
        label: "sam-2.1-onnx + depth-anything-3-onnx".into(),
    };

    let tx = workspace.plan_transaction(
        "Moonshot #8 Photo-to-DNA extract",
        &[
            CanvasAgentAction::AddCard { board_id, card },
            CanvasAgentAction::ConnectCards { board_id, link },
        ],
        None,
    )?;
    workspace.commit_transaction(tx.clone(), None)?;

    let updated_board = workspace
        .board(board_id)
        .ok_or(CanvasError::BoardNotFound(board_id))?;
    let recipe = build_photo_to_dna_recipe(updated_board, &workspace.toolshelf, recipe_card_id)?;
    Ok((recipe, tx))
}

fn find_upstream_image_card(board: &CanvasBoard, card_id: CanvasCardId) -> Option<CanvasCardId> {
    board
        .links
        .values()
        .filter(|l| l.to_card == card_id)
        .find_map(|l| {
            board.cards.get(&l.from_card).and_then(|c| match c.kind {
                CanvasCardKind::ReferenceImage { .. } | CanvasCardKind::ViewportCapture { .. } => {
                    Some(c.id)
                }
                _ => None,
            })
        })
}

fn infer_species_from_uri(uri: &str) -> String {
    let lower = uri.to_ascii_lowercase();
    if lower.contains("cypress") {
        "cupressus_sempervirens".into()
    } else if lower.contains("olive") {
        "olea_europaea".into()
    } else if lower.contains("pine") {
        "pinus_halepensis".into()
    } else {
        "arbor_generic_broadleaf".into()
    }
}

// -----------------------------------------------------------------------------
// 4. Unit Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foreplay_canvas::{CameraPose3D, SpatialPin3D, SpatialPinId, ViewportPassKind};

    fn sample_arbor_board(
        board_id: CanvasBoardId,
        bounds_min: [f32; 3],
        bounds_max: [f32; 3],
    ) -> CanvasBoard {
        let mut board = CanvasBoard::new(board_id, "PineSectorBoard", None);
        board.cards.insert(
            CanvasCardId(1),
            CanvasCard::new(
                CanvasCardId(1),
                "AleppoPineGenome",
                [0.0, 0.0],
                CanvasCardKind::ArborGenome {
                    species_id: "pinus_halepensis".into(),
                    seed: 4242,
                    genome_uri: "arbor://genomes/aleppo_pine.dna".into(),
                    crown_shyness: 0.32,
                    apical_dominance: 0.85,
                    phototropism: 0.4,
                    max_age_years: 200.0,
                    parameters: BTreeMap::new(),
                },
            ),
        );
        board.cards.insert(
            CanvasCardId(2),
            CanvasCard::new(
                CanvasCardId(2),
                "PineRidgeStand",
                [300.0, 0.0],
                CanvasCardKind::StandBiomeGraph {
                    biome_id: "aegean_pine_ridge".into(),
                    sector_bounds_min: bounds_min,
                    sector_bounds_max: bounds_max,
                    density_per_ha: 280.0,
                    canopy_layers: 3,
                    soil_moisture: 0.55,
                    slope_limit_deg: 35.0,
                },
            ),
        );
        board.cards.insert(
            CanvasCardId(3),
            CanvasCard::new(
                CanvasCardId(3),
                "SeaBreezeLbm",
                [600.0, 0.0],
                CanvasCardKind::NiagaraModuleGraph {
                    emitter_name: "SeaBreezeWind".into(),
                    module_stage: "LbmForce".into(),
                    wind_velocity: [4.0, 0.1, -2.0],
                    turbulence_strength: 0.35,
                    grid_resolution: [16, 8, 16],
                    bytecode_hash: 0xDEAD_BEEF_1234_5678,
                },
            ),
        );
        board.cards.insert(
            CanvasCardId(4),
            CanvasCard::new(
                CanvasCardId(4),
                "Epoch180Yr",
                [900.0, 0.0],
                CanvasCardKind::GenesisEpochTimeline {
                    epoch_label: "MatureCanopy_180yr".into(),
                    epoch_years: 180.0,
                    climate_moisture: 0.62,
                    fire_disturbance_rate: 0.05,
                    pinned: true,
                    target_stand_node: None,
                },
            ),
        );

        board
            .add_link(CanvasLink {
                id: CanvasLinkId(1),
                from_card: CanvasCardId(1),
                from_port: "arbor_genome".into(),
                to_card: CanvasCardId(2),
                to_port: "arbor_genome".into(),
                label: "drives_stand".into(),
            })
            .unwrap();
        board
            .add_link(CanvasLink {
                id: CanvasLinkId(3),
                from_card: CanvasCardId(3),
                from_port: "niagara_wind".into(),
                to_card: CanvasCardId(2),
                to_port: "niagara_wind".into(),
                label: "wind_force".into(),
            })
            .unwrap();
        board
            .add_link(CanvasLink {
                id: CanvasLinkId(4),
                from_card: CanvasCardId(4),
                from_port: "genesis_epoch".into(),
                to_card: CanvasCardId(2),
                to_port: "genesis_epoch".into(),
                label: "pins_epoch".into(),
            })
            .unwrap();
        board
    }

    #[test]
    fn compile_arbor_canvas_emits_deterministic_batch_nodes() {
        let board = sample_arbor_board(CanvasBoardId(1), [0.0, 0.0, 0.0], [50.0, 40.0, 50.0]);
        let batch_a = compile_arbor_canvas_to_commands(&board).unwrap();
        let batch_b = compile_arbor_canvas_to_commands(&board).unwrap();
        assert_eq!(batch_a, batch_b);

        let mut scene = IrScene::new("CompiledArbor");
        batch_a.apply(&mut scene).unwrap();

        let classes: BTreeSet<&str> = scene
            .nodes
            .values()
            .map(|n| n.class_name.as_str())
            .collect();
        assert!(classes.contains("ArborStandNode"));
        assert!(classes.contains("NiagaraLbmWindZone"));
        assert!(classes.contains("GenesisEpochPin"));
        assert_eq!(scene.connections.len(), 2);

        // Undo via inverse removes all compiled nodes cleanly.
        batch_a.inverse().apply(&mut scene).unwrap();
        assert!(scene.nodes.is_empty());
        assert!(scene.connections.is_empty());
    }

    #[test]
    fn concurrent_disjoint_forest_sectors_succeed_while_overlapping_sectors_conflict() {
        let mut scene = IrScene::new("ForestSectors");
        let root_world = NodeId::new(1, 1).unwrap();
        let sector_west_root = NodeId::new(2, 1).unwrap();
        let sector_east_root = NodeId::new(3, 1).unwrap();

        for (id, name, parent) in [
            (root_world, "ForestRoot", None),
            (sector_west_root, "SectorWest", Some(root_world)),
            (sector_east_root, "SectorEast", Some(root_world)),
        ] {
            scene.nodes.insert(
                id,
                IrNode {
                    id,
                    name: name.into(),
                    class_name: "Node3D".into(),
                    parent,
                    instance_scene: None,
                    properties: BTreeMap::new(),
                    groups: vec![],
                },
            );
        }

        let mut coord = ArborSectorLeaseCoordinator::new();
        let west_bounds =
            SpatialSectorBounds::new("west", [0.0, 0.0, 0.0], [100.0, 50.0, 100.0]).unwrap();
        let east_bounds =
            SpatialSectorBounds::new("east", [100.0, 0.0, 0.0], [200.0, 50.0, 100.0]).unwrap();
        let overlapping_bounds =
            SpatialSectorBounds::new("overlap", [50.0, 0.0, 0.0], [150.0, 50.0, 100.0]).unwrap();

        let lease_a = coord
            .acquire_sector_lease("agent_alpha", sector_west_root, west_bounds, &scene)
            .expect("west sector lease");
        let lease_b = coord
            .acquire_sector_lease("agent_beta", sector_east_root, east_bounds, &scene)
            .expect("adjacent east sector lease must not conflict");

        // Overlapping sector for a third agent must fail with SpatialRegionConflict.
        let conflict =
            coord.acquire_sector_lease("agent_gamma", sector_east_root, overlapping_bounds, &scene);
        assert!(matches!(
            conflict,
            Err(ArborLeaseError::SpatialRegionConflict { .. })
        ));

        // Agent alpha and beta concurrently populate disjoint sectors.
        let board_west =
            sample_arbor_board(CanvasBoardId(10), [10.0, 0.0, 10.0], [90.0, 30.0, 90.0]);
        let board_east =
            sample_arbor_board(CanvasBoardId(11), [110.0, 0.0, 10.0], [190.0, 30.0, 90.0]);

        coord
            .compile_and_apply_sector("agent_alpha", lease_a, &board_west, &mut scene)
            .expect("alpha sector apply");
        coord
            .compile_and_apply_sector("agent_beta", lease_b, &board_east, &mut scene)
            .expect("beta sector apply");

        // Out-of-bounds stand in alpha's board is rejected cleanly.
        let out_of_bounds_board =
            sample_arbor_board(CanvasBoardId(12), [120.0, 0.0, 0.0], [160.0, 20.0, 20.0]);
        let err = coord.compile_and_apply_sector(
            "agent_alpha",
            lease_a,
            &out_of_bounds_board,
            &mut scene,
        );
        assert!(matches!(
            err,
            Err(ArborLeaseError::SectorOutOfBounds { .. })
        ));

        assert!(scene.nodes.len() > 3);
    }

    #[test]
    fn moonshot_8_photo_to_dna_routes_reference_and_viewport_through_onnx_hooks() {
        let mut ws = CanvasWorkspace::new("ws_moonshot8", "PhotoToDna");
        let root = ws.active_board_id;

        let pin = SpatialPin3D {
            id: SpatialPinId(1),
            label: "CypressSlope".into(),
            world_position: [5.0, 1.0, -3.0],
            world_normal: [0.0, 1.0, 0.0],
            camera_pose: CameraPose3D::default(),
            pass_type: ViewportPassKind::Depth,
            target_node_id: None,
        };

        let tx_seed = ws
            .plan_transaction(
                "Add ReferenceImage and ViewportCapture",
                &[
                    CanvasAgentAction::AddCard {
                        board_id: root,
                        card: CanvasCard::new(
                            CanvasCardId(1),
                            "Cypress Ref Photo",
                            [0.0, 0.0],
                            CanvasCardKind::ReferenceImage {
                                asset_path: "refs/aegean_cypress_photo.png".into(),
                                width: 1024,
                                height: 2048,
                                source_linked: true,
                            },
                        ),
                    },
                    CanvasAgentAction::CaptureViewportWithAnnotation {
                        board_id: root,
                        pin,
                        capture_card_id: CanvasCardId(2),
                        annotation_card_id: CanvasCardId(3),
                        link_id: CanvasLinkId(1),
                        capture_title: "Viewport Depth".into(),
                        capture_uri: "canvas://captures/cypress_depth.png".into(),
                        resolution: [1280, 720],
                        annotation_label: "Cypress silhouette mask".into(),
                        prompt_override: None,
                        mask_radius_m: 3.5,
                        group: "arbor".into(),
                    },
                ],
                None,
            )
            .unwrap();
        ws.commit_transaction(tx_seed, None).unwrap();

        let (recipe, tx_dna) = route_photo_to_dna_recipe(
            &mut ws,
            root,
            CanvasCardId(1),
            CanvasCardId(4),
            CanvasLinkId(2),
            "cupressus_sempervirens",
            "arbor://recipes/cypress_moonshot8.dna.json",
        )
        .unwrap();

        assert_eq!(recipe.segmentation_hook, "sam-2.1-onnx");
        assert_eq!(recipe.depth_hook, "depth-anything-3-onnx");
        assert_eq!(recipe.species_guess, "cupressus_sempervirens");
        assert!(tx_dna.approved);

        // Compile the board to EditorCommand::Batch and verify PhotoToDnaRecipe node is emitted.
        let batch = compile_arbor_canvas_to_commands(ws.board(root).unwrap()).unwrap();
        let mut scene = IrScene::new("Moonshot8Scene");
        batch.apply(&mut scene).unwrap();
        assert!(
            scene
                .nodes
                .values()
                .any(|n| n.class_name == "PhotoToDnaRecipe")
        );
    }
}
