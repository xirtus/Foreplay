// SPDX-License-Identifier: MPL-2.0
//! The authored tetrahedral tier of a portable Persona region.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use super::{
    SecondaryMotionTarget,
    contact::SecondaryMotionCollider,
    garment::{
        GarmentCageProbe, GarmentContactConfig, GarmentLayerContactConfig, validate_layer_layout,
    },
    tetrahedral::{TetrahedralSurfaceBinding, TetrahedralTissueConfig, TetrahedralTissueState},
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CloseUpTissue {
    /// Points in the region joint's rest axes, relative to its origin, in metres.
    pub rest_points_m: Vec<[f32; 3]>,
    pub tetrahedra: Vec<[usize; 4]>,
    pub pinned_points: Vec<usize>,
    #[serde(default)]
    pub config: TetrahedralTissueConfig,
    pub surfaces: Vec<TissueSurface>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contacts: Vec<TissueContactBinding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub garment: Option<TissueGarment>,
}

/// An actual skinned garment patch, with one owner per written vertex.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TissueGarment {
    pub particles: Vec<GarmentSourceVertex>,
    pub triangles: Vec<[usize; 3]>,
    pub pinned: Vec<usize>,
    pub probes: Vec<GarmentCageProbe>,
    #[serde(default)]
    pub config: GarmentContactConfig,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transfer: Vec<GarmentTransfer>,
    /// First particle of each additional shell in inside-out order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_starts: Vec<usize>,
    /// Clearance and compliance of adjacent shells, independent of skin contact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_contact: Option<GarmentLayerContactConfig>,
}

/// A vertex in the exact source mesh, before skinning or alpha filtering.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GarmentSourceVertex {
    pub node: usize,
    pub primitive: usize,
    pub vertex: usize,
}

/// A second source vertex for a particle, for example across a material seam.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GarmentTransfer {
    pub particle: usize,
    pub node: usize,
    pub primitive: usize,
    pub vertex: usize,
}

impl TissueGarment {
    pub fn draw_vertices(&self) -> impl Iterator<Item = (usize, GarmentSourceVertex)> + '_ {
        self.particles
            .iter()
            .copied()
            .enumerate()
            .chain(self.transfer.iter().map(|entry| {
                (
                    entry.particle,
                    GarmentSourceVertex {
                        node: entry.node,
                        primitive: entry.primitive,
                        vertex: entry.vertex,
                    },
                )
            }))
    }

    fn validate(&self, cage_points: usize) -> Result<(), String> {
        if !(3..=4_096).contains(&self.particles.len())
            || !(1..=8_192).contains(&self.triangles.len())
            || !(1..=4_096).contains(&self.probes.len())
            || self.transfer.len() > 16_384
        {
            return Err("invalid coupled garment patch size".into());
        }
        let count = self.particles.len();
        self.config.validate()?;
        if self.layer_contact.is_some() && self.layer_starts.is_empty() {
            return Err("garment layer material needs multiple shells".into());
        }
        self.layer_contact.unwrap_or_default().validate()?;
        let pins: BTreeSet<_> = self.pinned.iter().copied().collect();
        if pins.is_empty()
            || pins.len() != self.pinned.len()
            || pins.len() == count
            || pins.iter().any(|&index| index >= count)
            || self.transfer.iter().any(|entry| entry.particle >= count)
        {
            return Err("invalid coupled garment pins or transfer indices".into());
        }
        let mut faces = BTreeSet::new();
        for &triangle in &self.triangles {
            let mut canonical = triangle;
            canonical.sort_unstable();
            if canonical[2] >= count
                || canonical[0] == canonical[1]
                || canonical[1] == canonical[2]
                || !faces.insert(canonical)
            {
                return Err("invalid or repeated coupled garment triangle".into());
            }
        }
        for probe in &self.probes {
            probe.validate(cage_points)?;
        }
        validate_layer_layout(count, &self.triangles, &self.pinned, &self.layer_starts)?;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TissueSurface {
    pub node: usize,
    pub primitive: usize,
    pub bindings: Vec<TissueVertexBinding>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TissueVertexBinding {
    pub vertex: usize,
    pub cage: TetrahedralSurfaceBinding,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TissueContactBinding {
    /// Defaults to the region anchor. A different joint can animate a fitted
    /// garment into contact independently of the underlying tissue.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint_node: Option<usize>,
    pub particles: Vec<usize>,
    pub collider: SecondaryMotionCollider,
}

impl CloseUpTissue {
    pub(super) fn validate(
        &self,
        anchor_node: usize,
        targets: &[SecondaryMotionTarget],
    ) -> Result<(), String> {
        if !(1..=64).contains(&self.surfaces.len()) || self.contacts.len() > 32 {
            return Err("close-up tissue exceeds cage or binding limits".into());
        }
        let points: Vec<_> = self
            .rest_points_m
            .iter()
            .copied()
            .map(Vec3::from_array)
            .collect();
        if points
            .iter()
            .any(|point| !point.is_finite() || point.abs().max_element() > 1.0)
        {
            return Err("close-up tissue points must be finite joint-local metres".into());
        }
        TetrahedralTissueState::new(&points, &self.tetrahedra, &self.pinned_points, self.config)?;

        let spring_vertices: BTreeMap<_, BTreeSet<_>> = targets
            .iter()
            .map(|target| {
                (
                    (target.node, target.primitive),
                    target.weights.iter().map(|weight| weight.vertex).collect(),
                )
            })
            .collect();
        let mut surfaces = BTreeSet::new();
        for surface in &self.surfaces {
            let key = (surface.node, surface.primitive);
            let vertex_set = spring_vertices
                .get(&key)
                .ok_or("close-up surface needs a matching spring target")?;
            if !surfaces.insert(key) || surface.bindings.is_empty() {
                return Err("close-up surface is empty or repeated".into());
            }
            let mut bindings = BTreeSet::new();
            for binding in &surface.bindings {
                if !vertex_set.contains(&binding.vertex) || !bindings.insert(binding.vertex) {
                    return Err("invalid or duplicated close-up vertex binding".into());
                }
                binding.cage.validate(self.tetrahedra.len())?;
            }
        }

        let pinned: BTreeSet<_> = self.pinned_points.iter().copied().collect();
        if let Some(garment) = &self.garment {
            garment.validate(points.len())?;
        }
        for contact in &self.contacts {
            contact.collider.validate()?;
            let mut particles = BTreeSet::new();
            if contact.particles.is_empty()
                || contact.particles.iter().any(|&index| {
                    index >= points.len() || pinned.contains(&index) || !particles.insert(index)
                })
            {
                return Err("close-up contact needs unique, mobile cage points".into());
            }
            if contact.joint_node.is_none_or(|node| node == anchor_node)
                && contact
                    .particles
                    .iter()
                    .any(|&index| contact.collider.signed_clearance_m(points[index]) < -1e-6)
            {
                return Err("close-up contact intersects its own rest cage".into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::secondary_motion::SecondaryMotionProfile;

    #[test]
    fn reciprocal_profile_accepts_pinned_skin_obstacles_and_checks_ownership() {
        let mut value = serde_json::json!({
            "version": 3,
            "regions": [{
                "id": "glute_left", "anchor_node": 1, "anchor_offset_m": [0, 0, 0],
                "frequency_hz": [5, 5, 5], "damping_ratio": [0.5, 0.5, 0.5],
                "max_offset_m": 0.03,
                "targets": [{"node": 2, "primitive": 0, "weights": [{"vertex": 0, "weight": 1.0}]}],
                "close_up": {
                    "rest_points_m": [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
                    "tetrahedra": [[0, 1, 2, 3]],
                    "pinned_points": [0, 1, 2],
                    "surfaces": [{"node": 2, "primitive": 0, "bindings": [
                        {"vertex": 0, "cage": {"tetrahedron": 0, "weights": [1, 0, 0, 0]}}
                    ]}],
                    "garment": {
                        "particles": [
                            {"node": 3, "primitive": 0, "vertex": 0},
                            {"node": 3, "primitive": 0, "vertex": 1},
                            {"node": 3, "primitive": 0, "vertex": 2}
                        ],
                        "triangles": [[0, 1, 2]], "pinned": [0],
                        "probes": [{"particles": [0, 1, 2, 3], "weights": [1, 0, 0, 0]}]
                    }
                }
            }]
        });
        let profile: SecondaryMotionProfile = serde_json::from_value(value.clone()).unwrap();
        profile
            .validate_bindings(|node| node == 1, |_, _| Some(3))
            .unwrap();

        value["version"] = 2.into();
        let profile: SecondaryMotionProfile = serde_json::from_value(value.clone()).unwrap();
        assert!(profile.validate().unwrap_err().contains("version 3"));

        value["version"] = 3.into();
        let mut stack = value.clone();
        let garment = &mut stack["regions"][0]["close_up"]["garment"];
        let particles = garment["particles"].as_array_mut().unwrap();
        particles.extend([0, 1, 2].map(|vertex| {
            serde_json::json!({
                "node": 4, "primitive": 0, "vertex": vertex
            })
        }));
        garment["layer_starts"] = serde_json::json!([3]);
        garment["triangles"] = serde_json::json!([[0, 1, 2], [3, 4, 5]]);
        garment["pinned"] = serde_json::json!([0, 3]);
        let profile: SecondaryMotionProfile = serde_json::from_value(stack.clone()).unwrap();
        assert!(profile.validate().unwrap_err().contains("version 4"));
        stack["version"] = 4.into();
        let profile: SecondaryMotionProfile = serde_json::from_value(stack).unwrap();
        profile
            .validate_bindings(|node| node == 1, |_, _| Some(3))
            .unwrap();

        value["regions"][0]["close_up"]["garment"]["transfer"] = serde_json::json!([
            {"particle": 1, "node": 2, "primitive": 0, "vertex": 0}
        ]);
        let profile: SecondaryMotionProfile = serde_json::from_value(value).unwrap();
        assert!(profile.validate().unwrap_err().contains("also receives"));
    }
}
