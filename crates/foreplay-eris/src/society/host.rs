// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Universal Host Seam allowing any game (Fernbank, SimCity-scale builder,
//! medieval village, sci-fi colony) to plug directly into Eris's society,
//! macro traffic, and `O(32)` town memetics layer without pulling in
//! game-specific renderers or entities.

/// Read-only view of the host game's road / transit network.
pub trait RoadGraph {
    /// Total number of directed or undirected road edges.
    fn edge_count(&self) -> usize;
    /// Length of `edge` in metres (must be finite and `> 0.0`).
    fn edge_length_m(&self, edge: u32) -> f32;
    /// Free-flow speed limit on `edge` in m/s (must be finite and `> 0.0`).
    fn edge_speed_mps(&self, edge: u32) -> f32;
    /// Concurrent vehicle capacity before BPR congestion climbs sharply.
    fn edge_capacity(&self, edge: u32) -> u32;
    /// Quarter/town ID that owns `edge`.
    fn edge_town(&self, edge: u32) -> u16;
    /// Connected outgoing edges from `edge` (for detour & flow routing).
    fn edge_neighbors(&self, edge: u32) -> &[u32];
}

/// Live physical incident forwarded across the host boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostIncident {
    Crash { edge: u32, driver: u32, severity_u8: u8 },
    RoadBlock { edge: u32, severity_u8: u8 },
    SupplyShortage { town: u16, depot_edge: u32, deficit_units: u32 },
    Fire { edge: u32, severity_u8: u8 },
}

/// Emergency and logistics units dispatched causally from society incidents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DispatchKind {
    Police,
    Ems,
    Tow,
    FireDept,
    Freight,
}

/// Optional live body/vehicle bridge for promoting nearest macro commuters
/// into real 3D rigs and receiving dispatches back into the host game.
pub trait BodyBridge {
    /// Current camera/player focus road edge (for meso/hero promotion).
    fn focus_edge(&self) -> Option<u32>;
    /// Called once per promoted resident driver (strictly ordered nearest-first).
    fn on_promote_driver(&mut self, resident: u32, edge: u32, speed_mps: f32, alert_level: u8);
    /// Called when an emergency unit (`Police`, `Ems`, `Tow`, `FireDept`, `Freight`) dispatches.
    fn on_dispatch(&mut self, kind: DispatchKind, target_edge: u32, incident_id: u32);
}

/// Compact edge entry for [`SimpleRoadGraph`].
#[derive(Clone, Debug)]
pub struct SimpleEdge {
    pub length_m: f32,
    pub free_speed_mps: f32,
    pub capacity: u32,
    pub town: u16,
    pub neighbors: Vec<u32>,
}

/// Standalone zero-dependency [`RoadGraph`] for tests, headless servers, and
/// games without a custom road container.
#[derive(Clone, Debug, Default)]
pub struct SimpleRoadGraph {
    edges: Vec<SimpleEdge>,
}

impl SimpleRoadGraph {
    #[must_use]
    pub fn new(edges: Vec<SimpleEdge>) -> Self {
        Self { edges }
    }

    /// Builds a deterministic bidirectional ring road of `n` edges across `towns`.
    /// Returns an empty graph when `n == 0`.
    #[must_use]
    pub fn ring(n: usize, towns: u16) -> Self {
        if n == 0 {
            return Self::default();
        }
        let t_count = towns.max(1);
        let edges = (0..n)
            .map(|i| {
                let prev = ((i + n - 1) % n) as u32;
                let next = ((i + 1) % n) as u32;
                let neighbors = if n == 1 {
                    Vec::new()
                } else if prev == next {
                    vec![next]
                } else {
                    vec![prev, next]
                };
                SimpleEdge {
                    length_m: 120.0,
                    free_speed_mps: 13.9,
                    capacity: 24,
                    town: (i % t_count as usize) as u16,
                    neighbors,
                }
            })
            .collect();
        Self { edges }
    }
}

impl RoadGraph for SimpleRoadGraph {
    fn edge_count(&self) -> usize {
        self.edges.len()
    }

    fn edge_length_m(&self, edge: u32) -> f32 {
        self.edges
            .get(edge as usize)
            .map_or(100.0, |e| if e.length_m.is_finite() && e.length_m > 0.0 { e.length_m } else { 100.0 })
    }

    fn edge_speed_mps(&self, edge: u32) -> f32 {
        self.edges
            .get(edge as usize)
            .map_or(13.9, |e| if e.free_speed_mps.is_finite() && e.free_speed_mps > 0.0 { e.free_speed_mps } else { 13.9 })
    }

    fn edge_capacity(&self, edge: u32) -> u32 {
        self.edges.get(edge as usize).map_or(1, |e| e.capacity.max(1))
    }

    fn edge_town(&self, edge: u32) -> u16 {
        self.edges.get(edge as usize).map_or(0, |e| e.town)
    }

    fn edge_neighbors(&self, edge: u32) -> &[u32] {
        self.edges.get(edge as usize).map_or(&[], |e| e.neighbors.as_slice())
    }
}
