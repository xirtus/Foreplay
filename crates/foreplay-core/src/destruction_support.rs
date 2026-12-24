// SPDX-License-Identifier: MPL-2.0
//! Neutral hand-over of a fractured object from authoring to a run-time destruction solver.
//!
//! The authoring crate (`foreplay-polyamour`) writes this document and the physics crate reads
//! it. Both already depend on this crate, so neither has to depend on the other.

use std::collections::BTreeMap;

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// One chunk of the hierarchy; leaves carry the bonds.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SupportChunk {
    /// Index-like id, unique in the document.
    pub id: u32,
    pub parent: Option<u32>,
    /// Id that survives a recook (piece id of the authoring side).
    pub stable_id: u64,
    pub centroid: Vec3,
    /// m^3.
    pub volume: f32,
    pub mass_kg: f32,
    /// Fixed to the world.
    pub anchored: bool,
}

/// Bond between two leaf chunks.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SupportBond {
    pub a: u32,
    pub b: u32,
    /// Shared face, m^2.
    pub area: f32,
    pub centroid: Vec3,
    /// Unit normal from `a` to `b`.
    pub normal: Vec3,
    /// Load limits, Pa.
    pub normal_strength_pa: f32,
    pub shear_strength_pa: f32,
    /// Impact limit, N*s (negative = never).
    pub impact_strength: f32,
    /// Fracture level that made the face (0 = first).
    pub level: u32,
}

/// Fractured object: chunk tree plus support graph.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct SupportHierarchyDesc {
    pub chunks: Vec<SupportChunk>,
    pub bonds: Vec<SupportBond>,
}

/// Faults in a [`SupportHierarchyDesc`].
#[derive(Clone, Copy, PartialEq, Debug, Error, Serialize, Deserialize)]
pub enum SupportError {
    #[error("chunk id {0} is used twice; give every chunk its own id")]
    DuplicateChunk(u32),
    #[error("chunk {chunk} names parent {parent}, which does not exist; add it or clear the link")]
    MissingParent { chunk: u32, parent: u32 },
    #[error("chunk {0} is its own ancestor; the hierarchy must be a tree")]
    Cycle(u32),
    #[error("bond {a}-{b} needs two different existing leaf chunks; bond the finest pieces")]
    BadBond { a: u32, b: u32 },
    #[error("chunk {0} has a mass, volume or position that is negative or not a number")]
    BadChunk(u32),
}

impl SupportHierarchyDesc {
    /// Check ids, tree shape, bond ends and numbers.
    ///
    /// # Errors
    /// The first [`SupportError`] in document order.
    pub fn validate(&self) -> Result<(), SupportError> {
        let mut parent = BTreeMap::new();
        for c in &self.chunks {
            if parent.insert(c.id, c.parent).is_some() {
                return Err(SupportError::DuplicateChunk(c.id));
            }
            if !(c.centroid.is_finite() && c.mass_kg >= 0.0 && c.volume >= 0.0) {
                return Err(SupportError::BadChunk(c.id));
            }
        }
        let mut inner = std::collections::BTreeSet::new();
        for c in &self.chunks {
            if let Some(p) = c.parent {
                if !parent.contains_key(&p) {
                    return Err(SupportError::MissingParent {
                        chunk: c.id,
                        parent: p,
                    });
                }
                inner.insert(p);
            }
        }
        for c in &self.chunks {
            let (mut at, mut steps) = (c.parent, 0);
            while let Some(p) = at {
                steps += 1;
                if steps > self.chunks.len() {
                    return Err(SupportError::Cycle(c.id));
                }
                at = parent.get(&p).copied().flatten();
            }
        }
        for b in &self.bonds {
            let leaf = |i: u32| parent.contains_key(&i) && !inner.contains(&i);
            if b.a == b.b || !leaf(b.a) || !leaf(b.b) {
                return Err(SupportError::BadBond { a: b.a, b: b.b });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faults_are_named() {
        let c = |id, parent| SupportChunk {
            id,
            parent,
            stable_id: 0,
            centroid: Vec3::ZERO,
            volume: 1.0,
            mass_kg: 1.0,
            anchored: false,
        };
        let bond = |a, b| SupportBond {
            a,
            b,
            area: 1.0,
            centroid: Vec3::ZERO,
            normal: Vec3::Y,
            normal_strength_pa: 1.0,
            shear_strength_pa: 1.0,
            impact_strength: 1.0,
            level: 0,
        };
        let mut d = SupportHierarchyDesc {
            chunks: vec![c(0, None), c(1, Some(0)), c(2, Some(0))],
            bonds: vec![bond(1, 2)],
        };
        assert_eq!(d.validate(), Ok(()));
        d.bonds[0] = bond(0, 2);
        assert_eq!(d.validate(), Err(SupportError::BadBond { a: 0, b: 2 }));
        d.bonds.clear();
        d.chunks[0].parent = Some(1);
        assert_eq!(d.validate(), Err(SupportError::Cycle(0)));
        d.chunks[0].parent = Some(9);
        assert!(matches!(
            d.validate(),
            Err(SupportError::MissingParent { .. })
        ));
        d.chunks[0] = c(1, None);
        assert_eq!(d.validate(), Err(SupportError::DuplicateChunk(1)));
        d.chunks = vec![SupportChunk {
            mass_kg: f32::NAN,
            ..c(0, None)
        }];
        assert_eq!(d.validate(), Err(SupportError::BadChunk(0)));
    }
}
