// SPDX-License-Identifier: MPL-2.0
//! Topology deltas (`foreplay-polyamour::topo_delta`).
//!
//! A [`TopoDelta`] records what an operator did to element identities when it changed
//! topology: which elements it created (and from which input element, if any), which input
//! elements it removed, and which surviving elements moved to a new index.
//!
//! Operators that keep topology unchanged return [`TopoDelta::identity`]. Operators that add,
//! remove or rewire elements (bevel, extrude, fracture, remesh, ...) describe the change so that
//! downstream consumers can:
//!
//! * carry selections, UV chart ids and constraint endpoints across a recook,
//! * decide which attributes must be re-interpolated (created elements with a parent),
//! * recook only the pieces whose elements were touched (piece-local recook),
//! * build an attribute-writer index that also knows *which elements* a node wrote.
//!
//! Element ids here are plain dense indices of the input (`old`) and output (`new`) geometry.
//! Index-stable ids (ids that survive across cooks) are a layer on top of this; a delta is the
//! per-cook mapping between two dense index spaces.
//!
//! The type is deliberately small: per-domain sorted vectors, no hashing, deterministic order,
//! serialisable. Build it with [`TopoDelta::from_index_map`] when an operator already keeps an
//! `old -> new` table, or push entries directly.
//!
//! Licensed under `MPL-2.0`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Element domain a delta entry refers to. Edges are included because topology ops (bevel,
/// bridge, shortest path) address edges even though edges carry no attribute columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TopoDomain {
    Point,
    Vertex,
    Primitive,
    Edge,
}

/// A created output element and the input element it was derived from (if any).
///
/// `parent` is what attribute interpolation copies or blends from; `None` means the element is
/// new geometry with no single source (e.g. a cap polygon), so defaults or rules apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CreatedElement {
    pub new: u32,
    pub parent: Option<u32>,
}

/// Change record for one domain.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainDelta {
    /// Output elements that did not exist in the input.
    pub created: Vec<CreatedElement>,
    /// Input elements that have no output counterpart.
    pub removed: Vec<u32>,
    /// Surviving elements whose index changed, as `(old, new)` pairs sorted by `old`.
    pub remapped: Vec<(u32, u32)>,
    /// Surviving elements (output indices) that kept their identity but whose topology or
    /// position changed in place (e.g. a bevelled face that keeps its primitive id).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modified: Vec<u32>,
}

impl DomainDelta {
    pub fn is_empty(&self) -> bool {
        self.created.is_empty()
            && self.removed.is_empty()
            && self.remapped.is_empty()
            && self.modified.is_empty()
    }

    /// Sorts every list so that two deltas describing the same change compare equal.
    pub fn normalize(&mut self) {
        self.created.sort();
        self.created.dedup();
        self.removed.sort_unstable();
        self.removed.dedup();
        self.remapped.sort_unstable();
        self.remapped.dedup();
        self.modified.sort_unstable();
        self.modified.dedup();
    }
}

/// Per-domain record of created / removed / remapped elements produced by one operator cook.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopoDelta {
    pub domains: BTreeMap<TopoDomain, DomainDelta>,
}

impl TopoDelta {
    /// The delta of an operator that kept every element at its index.
    pub fn identity() -> Self {
        Self::default()
    }

    /// True when no element was created, removed, moved or modified.
    pub fn is_identity(&self) -> bool {
        self.domains.values().all(DomainDelta::is_empty)
    }

    pub fn domain(&self, domain: TopoDomain) -> Option<&DomainDelta> {
        self.domains.get(&domain)
    }

    pub fn domain_mut(&mut self, domain: TopoDomain) -> &mut DomainDelta {
        self.domains.entry(domain).or_default()
    }

    pub fn push_created(&mut self, domain: TopoDomain, new: u32, parent: Option<u32>) {
        self.domain_mut(domain)
            .created
            .push(CreatedElement { new, parent });
    }

    pub fn push_removed(&mut self, domain: TopoDomain, old: u32) {
        self.domain_mut(domain).removed.push(old);
    }

    pub fn push_remapped(&mut self, domain: TopoDomain, old: u32, new: u32) {
        if old != new {
            self.domain_mut(domain).remapped.push((old, new));
        }
    }

    pub fn push_modified(&mut self, domain: TopoDomain, new: u32) {
        self.domain_mut(domain).modified.push(new);
    }

    /// Builds the delta for one domain from an `old -> new` table.
    ///
    /// `old_to_new[i]` is the output index of input element `i`, or `None` if it was removed.
    /// Output indices in `0..new_len` that no input maps to are recorded as created without a
    /// parent; use [`TopoDelta::push_created`] afterwards if the operator knows the parents.
    pub fn from_index_map(domain: TopoDomain, old_to_new: &[Option<u32>], new_len: u32) -> Self {
        let mut delta = Self::default();
        delta.add_index_map(domain, old_to_new, new_len);
        delta
    }

    /// Adds one domain's `old -> new` table to this delta (see [`TopoDelta::from_index_map`]).
    pub fn add_index_map(&mut self, domain: TopoDomain, old_to_new: &[Option<u32>], new_len: u32) {
        let mut hit = vec![false; new_len as usize];
        let d = self.domain_mut(domain);
        for (old, new) in old_to_new.iter().enumerate() {
            match new {
                Some(n) => {
                    if let Some(h) = hit.get_mut(*n as usize) {
                        *h = true;
                    }
                    if *n != old as u32 {
                        d.remapped.push((old as u32, *n));
                    }
                }
                None => d.removed.push(old as u32),
            }
        }
        for (new, h) in hit.iter().enumerate() {
            if !h {
                d.created.push(CreatedElement {
                    new: new as u32,
                    parent: None,
                });
            }
        }
        d.normalize();
        if d.is_empty() {
            self.domains.remove(&domain);
        }
    }

    /// Where input element `old` ended up: `Some(new)` (possibly unchanged) or `None` if removed.
    pub fn map_old(&self, domain: TopoDomain, old: u32) -> Option<u32> {
        let Some(d) = self.domains.get(&domain) else {
            return Some(old);
        };
        if d.removed.binary_search(&old).is_ok() {
            return None;
        }
        match d.remapped.binary_search_by_key(&old, |&(o, _)| o) {
            Ok(i) => Some(d.remapped[i].1),
            Err(_) => Some(old),
        }
    }

    /// Where output element `new` came from: the surviving input element it is, or the parent
    /// of a created element (`None` for a created element without a single parent).
    pub fn source_of(&self, domain: TopoDomain, new: u32) -> Option<u32> {
        let Some(d) = self.domains.get(&domain) else {
            return Some(new);
        };
        if let Some(c) = d.created.iter().find(|c| c.new == new) {
            return c.parent;
        }
        if let Some(&(old, _)) = d.remapped.iter().find(|&&(_, n)| n == new) {
            return Some(old);
        }
        Some(new)
    }

    /// Normalises every domain (sorted, deduplicated) and drops empty ones.
    pub fn normalize(&mut self) {
        for d in self.domains.values_mut() {
            d.normalize();
        }
        self.domains.retain(|_, d| !d.is_empty());
    }

    /// Element counts `(created, removed, remapped)` summed over every domain.
    pub fn counts(&self) -> (usize, usize, usize) {
        self.domains.values().fold((0, 0, 0), |acc, d| {
            (
                acc.0 + d.created.len(),
                acc.1 + d.removed.len(),
                acc.2 + d.remapped.len(),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_map_round_trip_and_lookup() {
        // 5 input points: #1 removed, #2..#4 shift down by one, plus two new points appended.
        let map = [Some(0), None, Some(1), Some(2), Some(3)];
        let delta = TopoDelta::from_index_map(TopoDomain::Point, &map, 6);
        let d = delta.domain(TopoDomain::Point).unwrap();
        assert_eq!(d.removed, vec![1]);
        assert_eq!(d.remapped, vec![(2, 1), (3, 2), (4, 3)]);
        assert_eq!(
            d.created.iter().map(|c| c.new).collect::<Vec<_>>(),
            vec![4, 5]
        );
        assert_eq!(delta.map_old(TopoDomain::Point, 0), Some(0));
        assert_eq!(delta.map_old(TopoDomain::Point, 1), None);
        assert_eq!(delta.map_old(TopoDomain::Point, 4), Some(3));
        assert_eq!(delta.map_old(TopoDomain::Primitive, 7), Some(7));
        assert_eq!(delta.counts(), (2, 1, 3));

        let json = serde_json::to_string(&delta).unwrap();
        let back: TopoDelta = serde_json::from_str(&json).unwrap();
        assert_eq!(back, delta);

        let ident = TopoDelta::from_index_map(TopoDomain::Point, &[Some(0), Some(1)], 2);
        assert!(ident.is_identity());
    }
}
