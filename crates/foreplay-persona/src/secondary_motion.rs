// SPDX-License-Identifier: MPL-2.0
//! Opt-in regional secondary deformation embedded in a Persona source GLB.

mod close_up;
pub mod contact;
pub mod garment;
mod solver;
pub mod tetrahedral;

use std::collections::{BTreeMap, BTreeSet};

use gltf::{Document, Semantic, mesh::Mode};
use serde::{Deserialize, Serialize};

pub use close_up::{
    CloseUpTissue, GarmentSourceVertex, GarmentTransfer, TissueContactBinding, TissueGarment,
    TissueSurface, TissueVertexBinding,
};
pub use contact::{
    SecondaryMotionCollider, SecondaryMotionContactProjection, project_secondary_motion_contact,
};
pub use solver::{
    SAG_DAMPING_RATIO, SAG_GRAVITY_M_S2, SAG_MAX_FREQUENCY_HZ, SAG_MIN_FREQUENCY_HZ,
    SecondaryMotionState, sag_frequency_hz,
};

pub const SECONDARY_MOTION_EXTRAS_KEY: &str = "foreplay_secondary_motion";
const SPRING_PROFILE_VERSION: u32 = 1;
const CLOSE_UP_PROFILE_VERSION: u32 = 2;
const COUPLED_GARMENT_PROFILE_VERSION: u32 = 3;
const LAYERED_GARMENT_PROFILE_VERSION: u32 = 4;

/// Source indices address the original GLB accessors, before deformation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SecondaryMotionProfile {
    pub version: u32,
    pub regions: Vec<SecondaryMotionRegion>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecondaryMotionRegionId {
    BreastLeft,
    BreastRight,
    GluteLeft,
    GluteRight,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SecondaryMotionRegion {
    pub id: SecondaryMotionRegionId,
    pub anchor_node: usize,
    /// Point in the anchor joint's local frame, in metres.
    pub anchor_offset_m: [f32; 3],
    /// Response along the animated GLB scene's X, Y, and Z axes.
    pub frequency_hz: [f32; 3],
    pub damping_ratio: [f32; 3],
    pub max_offset_m: f32,
    pub targets: Vec<SecondaryMotionTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub close_up: Option<CloseUpTissue>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SecondaryMotionTarget {
    pub node: usize,
    pub primitive: usize,
    pub weights: Vec<SecondaryMotionWeight>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SecondaryMotionWeight {
    pub vertex: usize,
    pub weight: f32,
}

impl SecondaryMotionProfile {
    pub fn validate(&self) -> Result<(), String> {
        if !matches!(
            self.version,
            SPRING_PROFILE_VERSION
                | CLOSE_UP_PROFILE_VERSION
                | COUPLED_GARMENT_PROFILE_VERSION
                | LAYERED_GARMENT_PROFILE_VERSION
        ) {
            return Err(format!(
                "unsupported secondary motion profile version {}",
                self.version
            ));
        }
        if !(1..=4).contains(&self.regions.len()) {
            return Err("secondary motion needs one to four regions".into());
        }

        let mut ids = BTreeSet::new();
        let mut combined_weights = BTreeMap::new();
        let mut cloth_owned = BTreeSet::new();
        for region in &self.regions {
            if !ids.insert(region.id) {
                return Err(format!("duplicate secondary motion region {:?}", region.id));
            }
            let valid_parameters = region
                .anchor_offset_m
                .iter()
                .all(|offset| (-1.0..=1.0).contains(offset))
                && region
                    .frequency_hz
                    .iter()
                    .all(|hz| (0.5..=30.0).contains(hz))
                && region
                    .damping_ratio
                    .iter()
                    .all(|ratio| (0.05..=4.0).contains(ratio))
                && (0.0..=0.25).contains(&region.max_offset_m)
                && region.max_offset_m > 0.0;
            if !valid_parameters || region.targets.is_empty() {
                return Err(format!(
                    "invalid parameters or missing targets for {:?}",
                    region.id
                ));
            }

            let mut targets = BTreeSet::new();
            for target in &region.targets {
                if !targets.insert((target.node, target.primitive)) || target.weights.is_empty() {
                    return Err(format!("duplicate or empty target in {:?}", region.id));
                }
                let mut vertices = BTreeSet::new();
                for entry in &target.weights {
                    if !(0.0..=1.0).contains(&entry.weight)
                        || entry.weight == 0.0
                        || !vertices.insert(entry.vertex)
                    {
                        return Err(format!(
                            "invalid or duplicate vertex weight in {:?}",
                            region.id
                        ));
                    }
                    let sum = combined_weights
                        .entry((target.node, target.primitive, entry.vertex))
                        .or_insert(0.0);
                    *sum += entry.weight;
                    if *sum > 1.0 + f32::EPSILON {
                        return Err("combined secondary motion weight exceeds one".into());
                    }
                }
            }
            if let Some(cage) = &region.close_up {
                if self.version < CLOSE_UP_PROFILE_VERSION {
                    return Err(
                        "close-up tissue requires secondary motion profile version 2 or newer"
                            .into(),
                    );
                }
                cage.validate(region.anchor_node, &region.targets)?;
                if let Some(garment) = &cage.garment {
                    if self.version < COUPLED_GARMENT_PROFILE_VERSION {
                        return Err(
                            "reciprocal garments require secondary motion profile version 3".into(),
                        );
                    }
                    if !garment.layer_starts.is_empty()
                        && self.version < LAYERED_GARMENT_PROFILE_VERSION
                    {
                        return Err(
                            "layered garments require secondary motion profile version 4".into(),
                        );
                    }
                    if garment
                        .draw_vertices()
                        .any(|(_, source)| !cloth_owned.insert(source))
                    {
                        return Err("a drawn garment vertex may have only one cloth owner".into());
                    }
                }
            }
        }
        if !cloth_owned.is_empty() {
            let owned = |node, primitive, vertex| {
                cloth_owned.contains(&GarmentSourceVertex {
                    node,
                    primitive,
                    vertex,
                })
            };
            for region in &self.regions {
                let overlaps = if let Some(cage) = &region.close_up {
                    cage.surfaces.iter().any(|surface| {
                        surface
                            .bindings
                            .iter()
                            .any(|entry| owned(surface.node, surface.primitive, entry.vertex))
                    })
                } else {
                    region.targets.iter().any(|target| {
                        target
                            .weights
                            .iter()
                            .any(|entry| owned(target.node, target.primitive, entry.vertex))
                    })
                };
                if overlaps {
                    return Err(
                        "a coupled cloth vertex also receives a tissue draw displacement".into(),
                    );
                }
            }
        }
        Ok(())
    }

    /// Validate that all selectors resolve to an active joint and drawable primitive.
    pub fn validate_bindings(
        &self,
        is_joint: impl Fn(usize) -> bool,
        vertex_count: impl Fn(usize, usize) -> Option<usize>,
    ) -> Result<(), String> {
        self.validate()?;
        for region in &self.regions {
            if !is_joint(region.anchor_node) {
                return Err(format!(
                    "secondary motion anchor {} is not a joint",
                    region.anchor_node
                ));
            }
            if let Some(cage) = &region.close_up {
                for contact in &cage.contacts {
                    if let Some(node) = contact.joint_node
                        && !is_joint(node)
                    {
                        return Err(format!(
                            "secondary motion contact anchor {node} is not a joint"
                        ));
                    }
                }
                if let Some(garment) = &cage.garment {
                    for (_, source) in garment.draw_vertices() {
                        if vertex_count(source.node, source.primitive)
                            .is_none_or(|count| source.vertex >= count)
                        {
                            return Err(format!(
                                "coupled garment refers to a missing source vertex ({}, {}, {})",
                                source.node, source.primitive, source.vertex
                            ));
                        }
                    }
                }
            }
            for target in &region.targets {
                let count = vertex_count(target.node, target.primitive).ok_or_else(|| {
                    format!(
                        "secondary motion target ({}, {}) is not drawable",
                        target.node, target.primitive
                    )
                })?;
                if target.weights.iter().any(|entry| entry.vertex >= count) {
                    return Err(format!(
                        "secondary motion weights exceed vertex count of ({}, {})",
                        target.node, target.primitive
                    ));
                }
            }
        }
        Ok(())
    }

    /// Verify selectors from the source JSON without reading the binary chunk.
    pub fn validate_glb_json_bindings(&self, json: &[u8]) -> Result<(), String> {
        let asset = gltf::Gltf::from_slice(json).map_err(|error| error.to_string())?;
        self.validate_gltf_bindings(&asset.document, None)
    }

    /// Preflight against the active glTF scene. Callers with an embedded
    /// buffer can also verify position and index streams before cooking.
    pub fn validate_gltf_bindings(
        &self,
        document: &Document,
        embedded_buffer: Option<&[u8]>,
    ) -> Result<(), String> {
        let nodes: Vec<_> = document.nodes().collect();
        let scene = document
            .default_scene()
            .or_else(|| document.scenes().next());
        let active = if let Some(scene) = scene {
            let mut active = BTreeSet::new();
            let mut pending: Vec<_> = scene.nodes().collect();
            while let Some(node) = pending.pop() {
                if active.insert(node.index()) {
                    pending.extend(node.children());
                }
            }
            active
        } else {
            (0..nodes.len()).collect()
        };
        let joints: BTreeSet<_> = active
            .iter()
            .filter_map(|&index| nodes[index].skin())
            .flat_map(|skin| skin.joints())
            .map(|joint| joint.index())
            .collect();
        self.validate_bindings(
            |node| active.contains(&node) && joints.contains(&node),
            |node, primitive| {
                if !active.contains(&node) {
                    return None;
                }
                let primitive = nodes[node].mesh()?.primitives().nth(primitive)?;
                if primitive.mode() != Mode::Triangles {
                    return None;
                }
                let count = primitive.get(&Semantic::Positions)?.count();
                let indices = primitive.indices();
                let triangle_entries = indices.as_ref().map_or(count, |indices| indices.count());
                if count == 0 || triangle_entries == 0 || triangle_entries % 3 != 0 {
                    return None;
                }
                if let Some(bin) = embedded_buffer {
                    let reader = primitive.reader(|buffer| (buffer.index() == 0).then_some(bin));
                    if reader.read_positions()?.len() != count {
                        return None;
                    }
                    if let Some(indices) = indices {
                        let values = reader.read_indices()?.into_u32();
                        if values.len() != indices.count()
                            || values.into_iter().any(|index| index as usize >= count)
                        {
                            return None;
                        }
                    }
                }
                Some(count)
            },
        )
    }

    /// Read the optional field from a glTF document's top-level extras.
    pub fn from_glb_extras(extras: Option<&str>) -> Result<Option<Self>, String> {
        let Some(extras) = extras else {
            return Ok(None);
        };
        let fields: serde_json::Value =
            serde_json::from_str(extras).map_err(|error| error.to_string())?;
        Self::from_glb_extras_value(fields)
    }

    /// Read the profile when the enclosing GLB JSON has already been decoded.
    pub fn from_glb_extras_value(mut extras: serde_json::Value) -> Result<Option<Self>, String> {
        let Some(profile) = extras
            .as_object_mut()
            .and_then(|fields| fields.remove(SECONDARY_MOTION_EXTRAS_KEY))
        else {
            return Ok(None);
        };
        let profile: Self = serde_json::from_value(profile).map_err(|error| error.to_string())?;
        profile.validate()?;
        Ok(Some(profile))
    }
}
