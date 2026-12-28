//! ORCA / RVO2 Crowd Avoidance, `NavigationObstacle3D`, and `NavigationLink3D`
//! (`foreplay-core::nav_crowd`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Clean-room pure-Rust implementation bridging seamlessly with
//! [`crate::navigation::NavMesh3D`] & [`crate::navigation::NavMeshQuery`]:
//! - [`NavigationLayers`]: 32-bit navigation layer & avoidance layer bitmasks.
//! - [`NavigationLink3D`]: Off-mesh bidirectional and one-way jump, ladder, drop, and
//!   portal links integrated into unified pathfinding ([`NavMapQuery`]).
//! - [`NavigationObstacle3D`]: Static polygonal wall segments and moving cylindrical obstacles.
//! - [`NavCrowdManager`]: Full 2D-XZ ORCA/RVO2 linear-program velocity obstacle solver
//!   (`linear_program_1`, `linear_program_2`, `linear_program_3` infeasible fallback) with
//!   deterministic spatial grid neighbor indexing and 3D vertical separation filtering.

use crate::navigation::{NavMesh3D, NavMeshQuery};
use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

// ============================================================================
// Navigation Bitmasks & Off-Mesh Links
// ============================================================================

/// 32-bit navigation layer mask matching Godot 4's `navigation_layers` / `avoidance_layers`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct NavigationLayers(pub u32);

impl Default for NavigationLayers {
    fn default() -> Self {
        Self(1)
    }
}

impl NavigationLayers {
    pub const NONE: Self = Self(0);
    pub const LAYER_1: Self = Self(1);
    pub const ALL: Self = Self(u32::MAX);

    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

/// Traversal semantic tag for off-mesh [`NavigationLink3D`] connections.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum NavLinkKind {
    #[default]
    Jump,
    Ladder,
    Drop,
    Portal,
}

/// Off-mesh connection linking two non-adjacent walkable regions (jumps, ladders, drops).
///
/// Mirrors `NavigationLink3D` (`scene/3d/navigation/navigation_link_3d.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct NavigationLink3D {
    pub id: u64,
    pub start_position: Vec3,
    pub end_position: Vec3,
    pub bidirectional: bool,
    pub enabled: bool,
    pub navigation_layers: NavigationLayers,
    pub enter_cost: f32,
    pub travel_cost: f32,
    pub kind: NavLinkKind,
}

impl NavigationLink3D {
    pub fn new(id: u64, start_position: Vec3, end_position: Vec3) -> Self {
        Self {
            id,
            start_position,
            end_position,
            bidirectional: true,
            enabled: true,
            navigation_layers: NavigationLayers::LAYER_1,
            enter_cost: 0.0,
            travel_cost: 1.0,
            kind: NavLinkKind::Jump,
        }
    }

    pub fn with_bidirectional(mut self, bidirectional: bool) -> Self {
        self.bidirectional = bidirectional;
        self
    }

    pub fn with_kind(mut self, kind: NavLinkKind) -> Self {
        self.kind = kind;
        self
    }

    pub fn with_layers(mut self, layers: NavigationLayers) -> Self {
        self.navigation_layers = layers;
        self
    }

    pub fn with_costs(mut self, enter_cost: f32, travel_cost: f32) -> Self {
        self.enter_cost = enter_cost.max(0.0);
        self.travel_cost = travel_cost.max(0.01);
        self
    }
}

/// Single step along a solved navigation path combining NavMesh corridors and off-mesh links.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum NavWaypoint {
    Walkable(Vec3),
    OffMeshLink {
        link_id: u64,
        kind: NavLinkKind,
        from: Vec3,
        to: Vec3,
    },
}

/// Complete layered navigation path produced by [`NavMapQuery`].
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct NavPath {
    pub waypoints: Vec<NavWaypoint>,
}

impl NavPath {
    pub fn positions(&self) -> Vec<Vec3> {
        let mut pts = Vec::with_capacity(self.waypoints.len() * 2);
        for wp in &self.waypoints {
            match wp {
                NavWaypoint::Walkable(p) => pts.push(*p),
                NavWaypoint::OffMeshLink { from, to, .. } => {
                    pts.push(*from);
                    pts.push(*to);
                }
            }
        }
        pts
    }
}

/// Layered NavMesh wrapper pairing polygon layer masks and travel costs with [`NavMesh3D`]
/// and off-mesh [`NavigationLink3D`]s without breaking [`crate::navigation`].
#[derive(Debug)]
pub struct NavMapQuery<'a> {
    pub mesh: &'a NavMesh3D,
    query: NavMeshQuery<'a>,
    polygon_layers: Vec<NavigationLayers>,
    polygon_costs: Vec<f32>,
    poly_adj: Vec<Vec<usize>>,
    links: Vec<NavigationLink3D>,
    pub link_snap_radius: f32,
}

type PathChainStep = (usize, usize, Option<(usize, bool)>);
type PolyAdjLinks = Vec<Vec<(usize, usize, bool, f32)>>;
type PolyParentStep = Option<(usize, Option<(usize, bool)>)>;

impl<'a> NavMapQuery<'a> {
    pub fn new(mesh: &'a NavMesh3D) -> Self {
        let n = mesh.polygons.len();
        let query = mesh.prepare();
        let mut poly_adj = vec![Vec::new(); n];
        for i in 0..n {
            for j in (i + 1)..n {
                if query.are_polygons_adjacent(i, j) {
                    poly_adj[i].push(j);
                    poly_adj[j].push(i);
                }
            }
        }
        Self {
            mesh,
            query,
            polygon_layers: vec![NavigationLayers::LAYER_1; n],
            polygon_costs: vec![1.0; n],
            poly_adj,
            links: Vec::new(),
            link_snap_radius: 2.0,
        }
    }

    pub fn set_polygon_layers(&mut self, poly_idx: usize, layers: NavigationLayers) {
        if let Some(slot) = self.polygon_layers.get_mut(poly_idx) {
            *slot = layers;
        }
    }

    pub fn set_polygon_cost(&mut self, poly_idx: usize, cost: f32) {
        if let Some(slot) = self.polygon_costs.get_mut(poly_idx) {
            *slot = cost.max(0.01);
        }
    }

    pub fn add_link(&mut self, link: NavigationLink3D) {
        self.links.push(link);
    }

    pub fn clear_links(&mut self) {
        self.links.clear();
    }

    fn closest_matching_polygon(
        &self,
        point: Vec3,
        agent_layers: NavigationLayers,
    ) -> Option<usize> {
        let p_arr = [point.x, point.y, point.z];
        if let Some(exact) = self.mesh.find_closest_polygon(p_arr)
            && self
                .polygon_layers
                .get(exact)
                .copied()
                .unwrap_or_default()
                .intersects(agent_layers)
        {
            return Some(exact);
        }
        // Fallback across all layer-compatible polygons
        let mut best = None;
        let mut best_d2 = f32::INFINITY;
        for (idx, &layers) in self.polygon_layers.iter().enumerate() {
            if !layers.intersects(agent_layers) {
                continue;
            }
            if let Some(c) = self.mesh.polygon_centroid(idx) {
                let d2 = Vec3::from(c).distance_squared(point);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = Some(idx);
                }
            }
        }
        best
    }

    /// Finds a shortest path across NavMesh polygons and enabled [`NavigationLink3D`]s
    /// respecting `agent_layers` bitmasks.
    pub fn find_path_with_links(
        &self,
        start: Vec3,
        target: Vec3,
        agent_layers: NavigationLayers,
    ) -> Option<NavPath> {
        self.find_path(start, target, agent_layers)
    }

    /// Internal path builder splitting walkable segments around off-mesh links and running
    /// [`NavMeshQuery::find_path`] funnel straightening on each surface run.
    fn assemble_path_segments(
        &self,
        start: Vec3,
        target: Vec3,
        steps: &[PathChainStep],
    ) -> NavPath {
        let mut waypoints = Vec::new();
        let mut seg_start = start;

        for &(_, _, link_opt) in steps {
            if let Some((link_idx, forward)) = link_opt {
                let link = &self.links[link_idx];
                let (from, to) = if forward {
                    (link.start_position, link.end_position)
                } else {
                    (link.end_position, link.start_position)
                };
                self.push_walkable_segment(&mut waypoints, seg_start, from);
                waypoints.push(NavWaypoint::OffMeshLink {
                    link_id: link.id,
                    kind: link.kind,
                    from,
                    to,
                });
                seg_start = to;
            }
        }
        self.push_walkable_segment(&mut waypoints, seg_start, target);
        NavPath { waypoints }
    }

    fn push_walkable_segment(&self, out: &mut Vec<NavWaypoint>, a: Vec3, b: Vec3) {
        if let Some(pts) = self.query.find_path([a.x, a.y, a.z], [b.x, b.y, b.z]) {
            for p in pts {
                push_walkable_point_dedup(out, Vec3::from(p));
            }
        } else {
            push_walkable_point_dedup(out, a);
            if a.distance_squared(b) > 1e-6 {
                out.push(NavWaypoint::Walkable(b));
            }
        }
    }
}

#[inline]
fn push_walkable_point_dedup(out: &mut Vec<NavWaypoint>, pt: Vec3) {
    if !matches!(out.last(), Some(NavWaypoint::Walkable(prev)) if prev.distance_squared(pt) < 1e-6)
    {
        out.push(NavWaypoint::Walkable(pt));
    }
}

impl<'a> NavMapQuery<'a> {
    /// Full layered A* pathfinder with off-mesh link support and per-segment funnel pulling.
    ///
    /// Mirrors `NavMeshQuery::find_path` + `NavigationServer3D` link traversal.
    pub fn find_path(
        &self,
        start: Vec3,
        target: Vec3,
        agent_layers: NavigationLayers,
    ) -> Option<NavPath> {
        let start_poly = self.closest_matching_polygon(start, agent_layers)?;
        let target_poly = self.closest_matching_polygon(target, agent_layers)?;

        if start_poly == target_poly {
            return Some(NavPath {
                waypoints: vec![NavWaypoint::Walkable(start), NavWaypoint::Walkable(target)],
            });
        }

        #[derive(Copy, Clone, PartialEq)]
        struct State {
            f: f32,
            poly: usize,
        }
        impl Eq for State {}
        impl Ord for State {
            fn cmp(&self, other: &Self) -> Ordering {
                other
                    .f
                    .total_cmp(&self.f)
                    .then_with(|| other.poly.cmp(&self.poly))
            }
        }
        impl PartialOrd for State {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let n = self.mesh.polygons.len();
        let mut adj_links: PolyAdjLinks = vec![Vec::new(); n];
        let snap_sq = self.link_snap_radius * self.link_snap_radius;

        for (li, link) in self.links.iter().enumerate() {
            if !link.enabled || !link.navigation_layers.intersects(agent_layers) {
                continue;
            }
            let Some(p_start) = self.closest_matching_polygon(link.start_position, agent_layers)
            else {
                continue;
            };
            let Some(p_end) = self.closest_matching_polygon(link.end_position, agent_layers) else {
                continue;
            };
            if poly_min_dist_sq(self.mesh, p_start, link.start_position) > snap_sq * 9.0
                || poly_min_dist_sq(self.mesh, p_end, link.end_position) > snap_sq * 9.0
            {
                continue;
            }
            let cost = link.enter_cost
                + link.start_position.distance(link.end_position) * link.travel_cost;
            adj_links[p_start].push((p_end, li, true, cost));
            if link.bidirectional {
                adj_links[p_end].push((p_start, li, false, cost));
            }
        }

        let goal_center = Vec3::from(self.mesh.polygon_centroid(target_poly)?);
        let mut dist = vec![f32::INFINITY; n];
        let mut parent: Vec<PolyParentStep> = vec![None; n];
        let mut heap = BinaryHeap::new();

        dist[start_poly] = 0.0;
        heap.push(State {
            f: Vec3::from(self.mesh.polygon_centroid(start_poly)?).distance(goal_center),
            poly: start_poly,
        });

        while let Some(State { poly, f }) = heap.pop() {
            let center = Vec3::from(self.mesh.polygon_centroid(poly)?);
            if f > dist[poly] + center.distance(goal_center) + 1e-3 {
                continue;
            }
            if poly == target_poly {
                let mut steps = Vec::new();
                let mut cur = poly;
                while let Some((prev, link_opt)) = parent[cur] {
                    steps.push((prev, cur, link_opt));
                    cur = prev;
                }
                steps.reverse();
                return Some(self.assemble_path_segments(start, target, &steps));
            }

            for &nb in &self.poly_adj[poly] {
                if !self.polygon_layers[nb].intersects(agent_layers) {
                    continue;
                }
                let nb_center = Vec3::from(self.mesh.polygon_centroid(nb)?);
                let cand = dist[poly] + center.distance(nb_center) * self.polygon_costs[nb];
                if cand < dist[nb] {
                    dist[nb] = cand;
                    parent[nb] = Some((poly, None));
                    heap.push(State {
                        f: cand + nb_center.distance(goal_center),
                        poly: nb,
                    });
                }
            }

            for &(to_poly, link_idx, forward, link_cost) in &adj_links[poly] {
                if !self.polygon_layers[to_poly].intersects(agent_layers) {
                    continue;
                }
                let nb_center = Vec3::from(self.mesh.polygon_centroid(to_poly)?);
                let cand = dist[poly] + link_cost;
                if cand < dist[to_poly] {
                    dist[to_poly] = cand;
                    parent[to_poly] = Some((poly, Some((link_idx, forward))));
                    heap.push(State {
                        f: cand + nb_center.distance(goal_center),
                        poly: to_poly,
                    });
                }
            }
        }

        None
    }
}

fn poly_min_dist_sq(mesh: &NavMesh3D, poly_idx: usize, p: Vec3) -> f32 {
    let mut best = mesh
        .polygon_centroid(poly_idx)
        .map_or(f32::INFINITY, |c| Vec3::from(c).distance_squared(p));
    if let Some(ids) = mesh.polygons.get(poly_idx) {
        for &vid in ids {
            if let Some(&v) = mesh.vertices.get(vid) {
                best = best.min(Vec3::from(v).distance_squared(p));
            }
        }
    }
    best
}

// ============================================================================
// NavigationObstacle3D
// ============================================================================

/// Dynamic circular and/or static polygonal obstacle for ORCA crowd avoidance.
///
/// Mirrors `NavigationObstacle3D` (`scene/3d/navigation/navigation_obstacle_3d.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct NavigationObstacle3D {
    pub id: u64,
    pub position: Vec3,
    pub velocity: Vec3,
    pub radius: f32,
    pub height: f32,
    /// Optional closed polygonal perimeter in world XZ (ordered CCW around obstacle interior).
    pub vertices: Vec<Vec3>,
    pub avoidance_enabled: bool,
    pub avoidance_layers: NavigationLayers,
    pub carve_navigation_mesh: bool,
}

impl NavigationObstacle3D {
    pub fn cylinder(id: u64, position: Vec3, radius: f32, height: f32) -> Self {
        Self {
            id,
            position,
            velocity: Vec3::ZERO,
            radius: radius.max(0.0),
            height: height.max(0.1),
            vertices: Vec::new(),
            avoidance_enabled: true,
            avoidance_layers: NavigationLayers::LAYER_1,
            carve_navigation_mesh: false,
        }
    }

    pub fn polygon(id: u64, position: Vec3, height: f32, vertices: Vec<Vec3>) -> Self {
        Self {
            id,
            position,
            velocity: Vec3::ZERO,
            radius: 0.0,
            height: height.max(0.1),
            vertices,
            avoidance_enabled: true,
            avoidance_layers: NavigationLayers::LAYER_1,
            carve_navigation_mesh: true,
        }
    }

    pub fn with_velocity(mut self, velocity: Vec3) -> Self {
        self.velocity = velocity;
        self
    }

    pub fn with_layers(mut self, layers: NavigationLayers) -> Self {
        self.avoidance_layers = layers;
        self
    }
}

// ============================================================================
// ORCA / RVO2 Linear Program Solver
// ============================================================================

/// 2D directed half-plane constraint in XZ velocity space (`det(direction, v - point) >= 0`).
///
/// Mirrors `RVO::Line` (`RVO2/src/Agent.h`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct OrcaLine {
    pub point: Vec2,
    pub direction: Vec2,
}

/// Crowd agent state participating in ORCA reciprocal velocity obstacle avoidance.
///
/// Mirrors `RVO::Agent` (`RVO2/src/Agent.h`) & Godot's `NavigationAgent3D` avoidance params.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CrowdAgent {
    pub id: u64,
    pub position: Vec3,
    pub velocity: Vec3,
    pub preferred_velocity: Vec3,
    pub radius: f32,
    pub height: f32,
    pub max_speed: f32,
    pub neighbor_dist: f32,
    pub max_neighbors: usize,
    pub time_horizon: f32,
    pub time_horizon_obst: f32,
    pub avoidance_layers: NavigationLayers,
    pub avoidance_mask: NavigationLayers,
    /// Relative priority in `[0.0, 1.0]` (`0.5` = equal reciprocal sharing; higher pushes others more).
    pub avoidance_priority: f32,
    pub avoidance_enabled: bool,
}

impl CrowdAgent {
    pub fn new(id: u64, position: Vec3, radius: f32, max_speed: f32) -> Self {
        Self {
            id,
            position,
            velocity: Vec3::ZERO,
            preferred_velocity: Vec3::ZERO,
            radius: radius.max(0.05),
            height: 1.8,
            max_speed: max_speed.max(0.0),
            neighbor_dist: (radius * 10.0).max(4.0),
            max_neighbors: 16,
            time_horizon: 2.0,
            time_horizon_obst: 1.2,
            avoidance_layers: NavigationLayers::LAYER_1,
            avoidance_mask: NavigationLayers::LAYER_1,
            avoidance_priority: 0.5,
            avoidance_enabled: true,
        }
    }
}

/// Cache-friendly Structure-of-Arrays agent state and reusable ORCA scratch buffers
/// owned by [`NavCrowdManager`] so steady-state `step()` calls perform zero heap allocations.
#[derive(Clone, Debug, Default)]
struct CrowdSoaScratch {
    ids: Vec<u64>,
    pos_xz: Vec<Vec2>,
    pos_y: Vec<f32>,
    vel_xz: Vec<Vec2>,
    pref_vel_xz: Vec<Vec2>,
    pref_vel_y: Vec<f32>,
    radius: Vec<f32>,
    height: Vec<f32>,
    max_speed: Vec<f32>,
    neighbor_dist: Vec<f32>,
    max_neighbors: Vec<usize>,
    time_horizon: Vec<f32>,
    time_horizon_obst: Vec<f32>,
    avoidance_layers: Vec<NavigationLayers>,
    avoidance_mask: Vec<NavigationLayers>,
    avoidance_priority: Vec<f32>,
    avoidance_enabled: Vec<bool>,
    new_vel: Vec<Vec3>,
    // Open-addressing spatial hash grid with intrusive linked lists
    next_in_cell: Vec<u32>,
    slot_keys: Vec<i64>,
    slot_heads: Vec<u32>,
    slot_stamps: Vec<u32>,
    stamp: u32,
    // Per-agent & LP3 solver scratch buffers
    orca_lines: Vec<OrcaLine>,
    neighbors: Vec<(f32, u64, usize)>,
    proj_lines: Vec<OrcaLine>,
}

impl CrowdSoaScratch {
    fn clear_soa(&mut self) {
        self.ids.clear();
        self.pos_xz.clear();
        self.pos_y.clear();
        self.vel_xz.clear();
        self.pref_vel_xz.clear();
        self.pref_vel_y.clear();
        self.radius.clear();
        self.height.clear();
        self.max_speed.clear();
        self.neighbor_dist.clear();
        self.max_neighbors.clear();
        self.time_horizon.clear();
        self.time_horizon_obst.clear();
        self.avoidance_layers.clear();
        self.avoidance_mask.clear();
        self.avoidance_priority.clear();
        self.avoidance_enabled.clear();
        self.new_vel.clear();
    }

    fn reserve_soa(&mut self, cap: usize, max_orca_hint: usize) {
        let cur = self.ids.capacity();
        if cap > cur {
            let add = cap - cur;
            self.ids.reserve(add);
            self.pos_xz.reserve(add);
            self.pos_y.reserve(add);
            self.vel_xz.reserve(add);
            self.pref_vel_xz.reserve(add);
            self.pref_vel_y.reserve(add);
            self.radius.reserve(add);
            self.height.reserve(add);
            self.max_speed.reserve(add);
            self.neighbor_dist.reserve(add);
            self.max_neighbors.reserve(add);
            self.time_horizon.reserve(add);
            self.time_horizon_obst.reserve(add);
            self.avoidance_layers.reserve(add);
            self.avoidance_mask.reserve(add);
            self.avoidance_priority.reserve(add);
            self.avoidance_enabled.reserve(add);
            self.new_vel.reserve(add);
        }
        if self.neighbors.capacity() < cap {
            self.neighbors.reserve(cap - self.neighbors.capacity());
        }
        if self.orca_lines.capacity() < max_orca_hint {
            self.orca_lines
                .reserve(max_orca_hint - self.orca_lines.capacity());
        }
        if self.proj_lines.capacity() < max_orca_hint {
            self.proj_lines
                .reserve(max_orca_hint - self.proj_lines.capacity());
        }
    }

    fn prepare(&mut self, agents: &mut [CrowdAgent], obst_count: usize, cell_sz: f32, dt: f32) {
        let n = agents.len();
        self.clear_soa();
        let max_nb = agents.iter().map(|a| a.max_neighbors).max().unwrap_or(16);
        let max_orca_hint = (max_nb + obst_count * 4 + 16).max(64);
        self.reserve_soa(n, max_orca_hint);

        for agent in agents.iter_mut() {
            agent.position = sanitize_vec3(agent.position);
            agent.velocity = sanitize_vec3(agent.velocity);
            agent.preferred_velocity = sanitize_vec3(agent.preferred_velocity);
            agent.radius = sanitize_pos_f32(agent.radius, 0.4).max(0.05);
            agent.height = sanitize_pos_f32(agent.height, 1.8).max(0.05);
            agent.max_speed = sanitize_pos_f32(agent.max_speed, 0.0).max(0.0);
            agent.neighbor_dist = sanitize_pos_f32(agent.neighbor_dist, 4.0).clamp(0.0, 1.0e4);
            agent.time_horizon = sanitize_pos_f32(agent.time_horizon, 2.0).max(dt);
            agent.time_horizon_obst = sanitize_pos_f32(agent.time_horizon_obst, 1.2).max(dt);
            let prio = sanitize_pos_f32(agent.avoidance_priority, 0.5).clamp(0.01, 0.99);

            self.ids.push(agent.id);
            self.pos_xz
                .push(Vec2::new(agent.position.x, agent.position.z));
            self.pos_y.push(agent.position.y);
            self.vel_xz
                .push(Vec2::new(agent.velocity.x, agent.velocity.z));
            self.pref_vel_xz.push(Vec2::new(
                agent.preferred_velocity.x,
                agent.preferred_velocity.z,
            ));
            self.pref_vel_y.push(agent.preferred_velocity.y);
            self.radius.push(agent.radius);
            self.height.push(agent.height);
            self.max_speed.push(agent.max_speed);
            self.neighbor_dist.push(agent.neighbor_dist);
            self.max_neighbors.push(agent.max_neighbors);
            self.time_horizon.push(agent.time_horizon);
            self.time_horizon_obst.push(agent.time_horizon_obst);
            self.avoidance_layers.push(agent.avoidance_layers);
            self.avoidance_mask.push(agent.avoidance_mask);
            self.avoidance_priority.push(prio);
            self.avoidance_enabled.push(agent.avoidance_enabled);
        }

        // Build deterministic zero-alloc open-addressing spatial grid
        let table_cap = (n * 4).next_power_of_two().max(64);
        if self.slot_stamps.len() < table_cap {
            self.slot_stamps.resize(table_cap, 0);
            self.slot_keys.resize(table_cap, 0);
            self.slot_heads.resize(table_cap, u32::MAX);
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.slot_stamps.fill(0);
            self.stamp = 1;
        }
        self.next_in_cell.resize(n, u32::MAX);

        let mask = self.slot_stamps.len() - 1;
        let stamp = self.stamp;
        // Reverse order ensures linked-list traversal yields ascending agent indices.
        for i in (0..n).rev() {
            let p = self.pos_xz[i];
            let key = pack_cell_key(
                quantize_grid_cell(p.x, cell_sz),
                quantize_grid_cell(p.y, cell_sz),
            );
            let mut slot = hash_cell_key(key) & mask;
            while self.slot_stamps[slot] == stamp && self.slot_keys[slot] != key {
                slot = (slot + 1) & mask;
            }
            if self.slot_stamps[slot] != stamp {
                self.slot_stamps[slot] = stamp;
                self.slot_keys[slot] = key;
                self.slot_heads[slot] = u32::MAX;
            }
            self.next_in_cell[i] = self.slot_heads[slot];
            self.slot_heads[slot] = i as u32;
        }
    }

    #[inline]
    fn try_push_neighbor(&mut self, i: usize, j: usize, range_sq: f32) {
        if j != i
            && self.avoidance_enabled[j]
            && self.avoidance_mask[i].intersects(self.avoidance_layers[j])
            && vertical_overlap(self.pos_y[i], self.height[i], self.pos_y[j], self.height[j])
        {
            let d2 = self.pos_xz[j].distance_squared(self.pos_xz[i]);
            if d2 <= range_sq {
                self.neighbors.push((d2, self.ids[j], j));
            }
        }
    }
    #[inline]
    fn lookup_cell_head(&self, key: i64) -> Option<u32> {
        let mask = self.slot_stamps.len() - 1;
        let stamp = self.stamp;
        let mut slot = hash_cell_key(key) & mask;
        while self.slot_stamps[slot] == stamp {
            if self.slot_keys[slot] == key {
                return Some(self.slot_heads[slot]);
            }
            slot = (slot + 1) & mask;
        }
        None
    }
}

#[inline]
fn pack_cell_key(cx: i32, cz: i32) -> i64 {
    ((cx as i64) << 32) | ((cz as u32) as i64)
}

#[inline]
fn hash_cell_key(key: i64) -> usize {
    let mut x = (key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    (x.wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 32) as usize
}

/// Deterministic RVO2/ORCA crowd simulation manager.
///
/// Mirrors `RVO::RVOSimulator` (`RVO2/src/RVOSimulator.cpp`), upgraded with SoA hot loops,
/// zero-allocation spatial grid neighbor pruning, priority-weighted responsibility sharing,
/// and rigid-obstacle push-out.
#[derive(Clone, Debug, Default)]
pub struct NavCrowdManager {
    pub agents: Vec<CrowdAgent>,
    pub obstacles: Vec<NavigationObstacle3D>,
    /// Cell size used for spatial grid acceleration in XZ.
    pub spatial_cell_size: f32,
    scratch: CrowdSoaScratch,
}

impl NavCrowdManager {
    pub fn new() -> Self {
        Self {
            agents: Vec::new(),
            obstacles: Vec::new(),
            spatial_cell_size: 4.0,
            scratch: CrowdSoaScratch::default(),
        }
    }

    pub fn add_agent(&mut self, agent: CrowdAgent) -> usize {
        let idx = self.agents.len();
        self.agents.push(agent);
        idx
    }

    pub fn add_obstacle(&mut self, obstacle: NavigationObstacle3D) -> usize {
        let idx = self.obstacles.len();
        self.obstacles.push(obstacle);
        idx
    }

    /// Computes safe ORCA velocities for every agent and advances positions by `dt` seconds.
    ///
    /// Mirrors `RVO::RVOSimulator::doStep` (`RVO2/src/RVOSimulator.cpp`).
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 1e-6 || self.agents.is_empty() {
            return;
        }
        let dt = dt.min(1.0);
        let cell_sz = if self.spatial_cell_size.is_finite() {
            self.spatial_cell_size.clamp(1.0, 1.0e4)
        } else {
            4.0
        };

        let n = self.agents.len();
        let scratch = &mut self.scratch;
        scratch.prepare(&mut self.agents, self.obstacles.len(), cell_sz, dt);

        for i in 0..n {
            let max_speed_a = scratch.max_speed[i];
            let pref2 = scratch.pref_vel_xz[i];
            let pref_y = scratch.pref_vel_y[i];
            let clamped_pref = if pref2.length_squared() > max_speed_a * max_speed_a {
                pref2.normalize_or_zero() * max_speed_a
            } else {
                pref2
            };

            if !scratch.avoidance_enabled[i] {
                scratch
                    .new_vel
                    .push(Vec3::new(clamped_pref.x, pref_y, clamped_pref.y));
                continue;
            }

            let pos_a = scratch.pos_xz[i];
            let pos_y_a = scratch.pos_y[i];
            let vel_a = scratch.vel_xz[i];
            let rad_a = scratch.radius[i];
            let height_a = scratch.height[i];
            let neighbor_dist_a = scratch.neighbor_dist[i];
            let mask_a = scratch.avoidance_mask[i];
            let tau_obst_a = scratch.time_horizon_obst[i];

            scratch.orca_lines.clear();

            // 1. Static polygon wall obstacle ORCA constraints
            for obst in &self.obstacles {
                if !obst.avoidance_enabled
                    || !mask_a.intersects(obst.avoidance_layers)
                    || !obst.position.is_finite()
                    || !obst.velocity.is_finite()
                    || !obst.height.is_finite()
                {
                    continue;
                }
                if !vertical_overlap(pos_y_a, height_a, obst.position.y, obst.height) {
                    continue;
                }
                if obst.vertices.len() >= 2 && obst.vertices.iter().all(|v| v.is_finite()) {
                    add_polygon_obstacle_orca_lines_soa(
                        pos_a,
                        vel_a,
                        rad_a,
                        tau_obst_a,
                        neighbor_dist_a,
                        obst,
                        dt,
                        &mut scratch.orca_lines,
                    );
                }
            }
            let num_obst_lines = scratch.orca_lines.len();

            // 2. Dynamic cylindrical obstacles (non-cooperative: agent takes 1.0 responsibility)
            for obst in &self.obstacles {
                if !obst.avoidance_enabled
                    || !obst.radius.is_finite()
                    || obst.radius <= 0.0
                    || !obst.position.is_finite()
                    || !obst.velocity.is_finite()
                    || !obst.height.is_finite()
                    || !mask_a.intersects(obst.avoidance_layers)
                {
                    continue;
                }
                if !vertical_overlap(pos_y_a, height_a, obst.position.y, obst.height) {
                    continue;
                }
                if let Some(line) = compute_circle_orca_line(
                    pos_a,
                    vel_a,
                    rad_a,
                    Vec2::new(obst.position.x, obst.position.z),
                    Vec2::new(obst.velocity.x, obst.velocity.z),
                    obst.radius,
                    tau_obst_a,
                    dt,
                    1.0,
                ) {
                    scratch.orca_lines.push(line);
                }
            }

            // 3. Gather nearby cooperative agents via zero-alloc SoA spatial grid
            let cx = quantize_grid_cell(pos_a.x, cell_sz);
            let cz = quantize_grid_cell(pos_a.y, cell_sz);
            let cell_rad = ((neighbor_dist_a / cell_sz).ceil() as i32).clamp(0, 64);
            let grid_side = (2 * cell_rad + 1) as usize;
            let range_sq = neighbor_dist_a * neighbor_dist_a;
            scratch.neighbors.clear();

            if n <= 24 || grid_side.saturating_mul(grid_side) >= n {
                for j in 0..n {
                    scratch.try_push_neighbor(i, j, range_sq);
                }
            } else {
                for dz in -cell_rad..=cell_rad {
                    for dx in -cell_rad..=cell_rad {
                        let key = pack_cell_key(cx.saturating_add(dx), cz.saturating_add(dz));
                        if let Some(mut j_u32) = scratch.lookup_cell_head(key) {
                            while j_u32 != u32::MAX {
                                let j = j_u32 as usize;
                                scratch.try_push_neighbor(i, j, range_sq);
                                j_u32 = scratch.next_in_cell[j];
                            }
                        }
                    }
                }
            }

            scratch.neighbors.sort_unstable_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            scratch.neighbors.truncate(scratch.max_neighbors[i]);

            let w_a = scratch.avoidance_priority[i];
            let tau_a = scratch.time_horizon[i];
            for k in 0..scratch.neighbors.len() {
                let j = scratch.neighbors[k].2;
                let w_b = scratch.avoidance_priority[j];
                let responsibility = w_b / (w_a + w_b);
                if let Some(line) = compute_circle_orca_line(
                    pos_a,
                    vel_a,
                    rad_a,
                    scratch.pos_xz[j],
                    scratch.vel_xz[j],
                    scratch.radius[j],
                    tau_a,
                    dt,
                    responsibility,
                ) {
                    scratch.orca_lines.push(line);
                }
            }

            // 4. Solve 2D linear program (with infeasible fallback LP3 using reusable scratch)
            let mut opt_vel = Vec2::ZERO;
            let line_fail = linear_program_2(
                &scratch.orca_lines,
                max_speed_a,
                clamped_pref,
                false,
                &mut opt_vel,
            );
            if line_fail < scratch.orca_lines.len() {
                linear_program_3_scratch(
                    &scratch.orca_lines,
                    num_obst_lines,
                    line_fail,
                    max_speed_a,
                    &mut opt_vel,
                    &mut scratch.proj_lines,
                );
            }

            let safe_opt = if opt_vel.is_finite() {
                opt_vel
            } else {
                Vec2::ZERO
            };
            scratch
                .new_vel
                .push(Vec3::new(safe_opt.x, pref_y, safe_opt.y));
        }

        // Integrate velocities -> positions
        for (agent, &v) in self.agents.iter_mut().zip(&self.scratch.new_vel) {
            agent.velocity = sanitize_vec3(v);
            let next_pos = agent.position + agent.velocity * dt;
            agent.position = sanitize_vec3(next_pos);
        }
    }
}

#[inline]
fn sanitize_pos_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        if v.x.is_finite() { v.x } else { 0.0 },
        if v.y.is_finite() { v.y } else { 0.0 },
        if v.z.is_finite() { v.z } else { 0.0 },
    )
}

#[inline]
fn quantize_grid_cell(coord: f32, cell_sz: f32) -> i32 {
    if !coord.is_finite() {
        return 0;
    }
    (coord / cell_sz).floor().clamp(-1.0e6, 1.0e6) as i32
}

fn vertical_overlap(ya: f32, ha: f32, yb: f32, hb: f32) -> bool {
    ya < yb + hb && yb < ya + ha
}

#[inline]
fn det(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

/// Constructs an ORCA half-plane constraint between disc A and disc B.
///
/// Mirrors `RVO::Agent::computeNewVelocity` (`RVO2/src/Agent.cpp`).
#[allow(clippy::too_many_arguments)]
fn compute_circle_orca_line(
    pos_a: Vec2,
    vel_a: Vec2,
    rad_a: f32,
    pos_b: Vec2,
    vel_b: Vec2,
    rad_b: f32,
    time_horizon: f32,
    dt: f32,
    responsibility: f32,
) -> Option<OrcaLine> {
    let rel_pos = pos_b - pos_a;
    let rel_vel = vel_a - vel_b;
    let dist_sq = rel_pos.length_squared();
    let combined_rad = rad_a + rad_b;
    let combined_rad_sq = combined_rad * combined_rad;
    let inv_tau = 1.0 / time_horizon.max(dt);

    let (direction, u) = if dist_sq > combined_rad_sq {
        let w = rel_vel - inv_tau * rel_pos;
        let w_len_sq = w.length_squared();
        let dot1 = w.dot(rel_pos);
        if dot1 < 0.0 && dot1 * dot1 > combined_rad_sq * w_len_sq {
            let w_len = w_len_sq.sqrt();
            let unit_w = if w_len > 1e-7 {
                w / w_len
            } else {
                -rel_pos.normalize_or(Vec2::X)
            };
            let dir = Vec2::new(unit_w.y, -unit_w.x);
            let u = (combined_rad * inv_tau - w_len) * unit_w;
            (dir, u)
        } else {
            let leg = (dist_sq - combined_rad_sq).max(0.0).sqrt();
            let dir = if det(rel_pos, w) > 0.0 {
                // Left leg
                Vec2::new(
                    rel_pos.x * leg - rel_pos.y * combined_rad,
                    rel_pos.x * combined_rad + rel_pos.y * leg,
                ) / dist_sq
            } else {
                // Right leg
                -Vec2::new(
                    rel_pos.x * leg + rel_pos.y * combined_rad,
                    -rel_pos.x * combined_rad + rel_pos.y * leg,
                ) / dist_sq
            };
            let dot2 = rel_vel.dot(dir);
            let u = dot2 * dir - rel_vel;
            (dir, u)
        }
    } else {
        // Currently colliding / penetrating: push apart within one timestep
        let inv_dt = 1.0 / dt.max(1e-4);
        let w = rel_vel - inv_dt * rel_pos;
        let w_len = w.length();
        let unit_w = if w_len > 1e-7 {
            w / w_len
        } else {
            -rel_pos.normalize_or(Vec2::X)
        };
        let dir = Vec2::new(unit_w.y, -unit_w.x);
        let u = (combined_rad * inv_dt - w_len) * unit_w;
        (dir, u)
    };

    if !direction.is_finite() || !u.is_finite() {
        return None;
    }
    Some(OrcaLine {
        point: vel_a + responsibility * u,
        direction,
    })
}

#[inline]
fn obstacle_leg_dirs(rel: Vec2, radius: f32, rel_sq: f32) -> (Vec2, Vec2) {
    let leg = (rel_sq - radius * radius).max(0.0).sqrt();
    let inv = 1.0 / rel_sq.max(1e-6);
    (
        Vec2::new(rel.x * leg - rel.y * radius, rel.x * radius + rel.y * leg) * inv,
        Vec2::new(rel.x * leg + rel.y * radius, -rel.x * radius + rel.y * leg) * inv,
    )
}

#[inline]
fn push_polygon_orca_line(
    lines: &mut Vec<OrcaLine>,
    cutoff: Vec2,
    obst_vel: Vec2,
    r_inv_tau: f32,
    dir: Vec2,
) {
    let n = Vec2::new(-dir.y, dir.x);
    lines.push(OrcaLine {
        point: cutoff + r_inv_tau * n + obst_vel,
        direction: dir,
    });
}

#[allow(clippy::too_many_arguments)]
fn add_polygon_obstacle_orca_lines_soa(
    pos_a: Vec2,
    vel_a: Vec2,
    r: f32,
    time_horizon_obst: f32,
    neighbor_dist: f32,
    obst: &NavigationObstacle3D,
    dt: f32,
    lines: &mut Vec<OrcaLine>,
) {
    let n = obst.vertices.len();
    let mut area2 = 0.0f32;
    if n >= 3 {
        for i in 0..n {
            let a = obst.vertices[i];
            let b = obst.vertices[(i + 1) % n];
            area2 += a.x * b.z - b.x * a.z;
        }
    }
    let reverse_winding = n >= 3 && area2 < 0.0;

    let inv_tau = 1.0 / time_horizon_obst.max(dt);
    let obst_vel = Vec2::new(obst.velocity.x, obst.velocity.z);
    let rel_vel = vel_a - obst_vel;
    let r_sq = r * r;
    let max_range_sq = (neighbor_dist + r).powi(2);

    for idx in 0..n {
        let (i0, i1) = if reverse_winding {
            let a = n - 1 - idx;
            (a, (a + n - 1) % n)
        } else {
            (idx, (idx + 1) % n)
        };
        let p1 = obst.position + obst.vertices[i0];
        let p2 = obst.position + obst.vertices[i1];
        let r1 = Vec2::new(p1.x, p1.z) - pos_a;
        let r2 = Vec2::new(p2.x, p2.z) - pos_a;
        let seg = r2 - r1;
        if n >= 3 && det(seg, -r1) > 1e-4 {
            continue;
        }
        let seg_len_sq = seg.length_squared();
        if seg_len_sq < 1e-8 {
            continue;
        }
        let seg_dir = seg / seg_len_sq.sqrt();
        let s = (-r1.dot(seg)) / seg_len_sq;
        let closest = r1 + seg * s.clamp(0.0, 1.0);
        let dist_sq = closest.length_squared();
        if dist_sq > max_range_sq {
            continue;
        }

        if lines.iter().any(|l| {
            det(inv_tau * r1 - l.point, l.direction) - inv_tau * r >= -1e-5
                && det(inv_tau * r2 - l.point, l.direction) - inv_tau * r >= -1e-5
        }) {
            continue;
        }

        let r1_sq = r1.length_squared();
        let r2_sq = r2.length_squared();
        let dist_sq_line = (-r1 - (-r1.dot(seg_dir)) * seg_dir).length_squared();

        if s < 0.0 && dist_sq <= r_sq {
            if r1_sq > 1e-8 {
                lines.push(OrcaLine {
                    point: obst_vel,
                    direction: Vec2::new(-r1.y, r1.x).normalize_or_zero(),
                });
            }
            continue;
        } else if s > 1.0 && dist_sq <= r_sq {
            if r2_sq > 1e-8 && det(r2, seg_dir) >= 0.0 {
                lines.push(OrcaLine {
                    point: obst_vel,
                    direction: Vec2::new(-r2.y, r2.x).normalize_or_zero(),
                });
            }
            continue;
        } else if (0.0..=1.0).contains(&s) && dist_sq_line <= r_sq {
            lines.push(OrcaLine {
                point: obst_vel,
                direction: -seg_dir,
            });
            continue;
        }

        let (left_leg_dir, right_leg_dir) = if s < 0.0 && dist_sq_line <= r_sq {
            obstacle_leg_dirs(r1, r, r1_sq)
        } else if s > 1.0 && dist_sq_line <= r_sq {
            obstacle_leg_dirs(r2, r, r2_sq)
        } else {
            (
                obstacle_leg_dirs(r1, r, r1_sq).0,
                obstacle_leg_dirs(r2, r, r2_sq).1,
            )
        };

        let left_cutoff = inv_tau * r1;
        let right_cutoff = inv_tau * r2;
        let cutoff_vec = right_cutoff - left_cutoff;
        let cutoff_len_sq = cutoff_vec.length_squared();
        let t = if cutoff_len_sq < 1e-8 {
            0.5
        } else {
            (rel_vel - left_cutoff).dot(cutoff_vec) / cutoff_len_sq
        };
        let t_left = (rel_vel - left_cutoff).dot(left_leg_dir);
        let t_right = (rel_vel - right_cutoff).dot(right_leg_dir);

        if (t < 0.0 && t_left < 0.0) || (t > 1.0 && t_right < 0.0) {
            let ref_cut = if t < 0.0 { left_cutoff } else { right_cutoff };
            let unit_w = (rel_vel - ref_cut).normalize_or(Vec2::X);
            lines.push(OrcaLine {
                point: ref_cut + r * inv_tau * unit_w + obst_vel,
                direction: Vec2::new(unit_w.y, -unit_w.x),
            });
        } else {
            let dist_sq_cutoff = if (0.0..=1.0).contains(&t) {
                (rel_vel - (left_cutoff + t * cutoff_vec)).length_squared()
            } else {
                f32::INFINITY
            };
            let dist_sq_left = if t_left >= 0.0 {
                (rel_vel - (left_cutoff + t_left * left_leg_dir)).length_squared()
            } else {
                f32::INFINITY
            };
            let dist_sq_right = if t_right >= 0.0 {
                (rel_vel - (right_cutoff + t_right * right_leg_dir)).length_squared()
            } else {
                f32::INFINITY
            };

            if dist_sq_cutoff <= dist_sq_left && dist_sq_cutoff <= dist_sq_right {
                push_polygon_orca_line(lines, left_cutoff, obst_vel, r * inv_tau, -seg_dir);
            } else if dist_sq_left <= dist_sq_right {
                push_polygon_orca_line(lines, left_cutoff, obst_vel, r * inv_tau, left_leg_dir);
            } else {
                push_polygon_orca_line(lines, right_cutoff, obst_vel, r * inv_tau, -right_leg_dir);
            }
        }
    }
}

/// 1D linear program along constraint `line_no` minimizing deviation from `opt_velocity`
/// within circular `radius` and prior `lines[0..line_no]`.
///
/// Mirrors `RVO::linearProgram1` (`RVO2/src/Agent.cpp`).
pub fn linear_program_1(
    lines: &[OrcaLine],
    line_no: usize,
    radius: f32,
    opt_velocity: Vec2,
    direction_opt: bool,
    result: &mut Vec2,
) -> bool {
    let line = lines[line_no];
    // Re-center line anchor orthogonally to the origin in f64 so |point| <= radius when feasible,
    // eliminating catastrophic cancellation from far-off near-parallel intersections in lp3.
    let d_x = f64::from(line.direction.x);
    let d_y = f64::from(line.direction.y);
    let d_len = (d_x * d_x + d_y * d_y).sqrt();
    if d_len <= f64::EPSILON {
        return false;
    }
    let d_x = d_x / d_len;
    let d_y = d_y / d_len;
    let p_x = f64::from(line.point.x);
    let p_y = f64::from(line.point.y);
    let dp = p_x * d_x + p_y * d_y;
    let perp_x = p_x - dp * d_x;
    let perp_y = p_y - dp * d_y;
    let r = f64::from(radius);
    let discriminant = r * r - (perp_x * perp_x + perp_y * perp_y);
    if discriminant < 0.0 {
        return false;
    }
    let sqrt_disc = discriminant.sqrt();
    let mut t_left = -sqrt_disc;
    let mut t_right = sqrt_disc;

    for other in &lines[..line_no] {
        let od_x = f64::from(other.direction.x);
        let od_y = f64::from(other.direction.y);
        let op_x = f64::from(other.point.x);
        let op_y = f64::from(other.point.y);
        let denominator = d_x * od_y - d_y * od_x;
        let numerator = od_x * (perp_y - op_y) - od_y * (perp_x - op_x);

        if denominator.abs() <= 1e-6 {
            if numerator < 0.0 {
                return false;
            }
            continue;
        }

        let t = numerator / denominator;
        if denominator >= 0.0 {
            t_right = t_right.min(t);
        } else {
            t_left = t_left.max(t);
        }
        if t_left > t_right + 1e-6 {
            return false;
        }
    }

    if t_left > t_right {
        t_left = 0.5 * (t_left + t_right);
        t_right = t_left;
    }

    let t = if direction_opt {
        if f64::from(opt_velocity.x) * d_x + f64::from(opt_velocity.y) * d_y > 0.0 {
            t_right
        } else {
            t_left
        }
    } else {
        ((f64::from(opt_velocity.x) - perp_x) * d_x + (f64::from(opt_velocity.y) - perp_y) * d_y)
            .clamp(t_left, t_right)
    };
    *result = Vec2::new((perp_x + t * d_x) as f32, (perp_y + t * d_y) as f32);
    true
}

/// 2D incremental linear program returning the index of the first failing constraint (or `lines.len()`).
///
/// Mirrors `RVO::linearProgram2` (`RVO2/src/Agent.cpp`).
pub fn linear_program_2(
    lines: &[OrcaLine],
    radius: f32,
    opt_velocity: Vec2,
    direction_opt: bool,
    result: &mut Vec2,
) -> usize {
    if direction_opt {
        *result = opt_velocity * radius;
    } else if opt_velocity.length_squared() > radius * radius {
        *result = opt_velocity.normalize_or_zero() * radius;
    } else {
        *result = opt_velocity;
    }

    for (i, line) in lines.iter().enumerate() {
        if det(line.direction, line.point - *result) > 0.0 {
            let temp = *result;
            if !linear_program_1(lines, i, radius, opt_velocity, direction_opt, result) {
                *result = temp;
                return i;
            }
        }
    }
    lines.len()
}

/// 3D-projected minimum-penetration fallback when constraints are mutually infeasible.
///
/// Mirrors `RVO::linearProgram3` (`RVO2/src/Agent.cpp`).
pub fn linear_program_3(
    lines: &[OrcaLine],
    num_obst_lines: usize,
    begin_line: usize,
    radius: f32,
    result: &mut Vec2,
) {
    let mut proj_lines = Vec::with_capacity(lines.len());
    linear_program_3_scratch(
        lines,
        num_obst_lines,
        begin_line,
        radius,
        result,
        &mut proj_lines,
    );
}

fn linear_program_3_scratch(
    lines: &[OrcaLine],
    num_obst_lines: usize,
    begin_line: usize,
    radius: f32,
    result: &mut Vec2,
    proj_lines: &mut Vec<OrcaLine>,
) {
    let mut distance = 0.0f32;

    for i in begin_line..lines.len() {
        if det(lines[i].direction, lines[i].point - *result) > distance {
            proj_lines.clear();
            proj_lines.extend_from_slice(&lines[..num_obst_lines]);

            for j in num_obst_lines..i {
                let di_x = f64::from(lines[i].direction.x);
                let di_y = f64::from(lines[i].direction.y);
                let dj_x = f64::from(lines[j].direction.x);
                let dj_y = f64::from(lines[j].direction.y);
                let pi_x = f64::from(lines[i].point.x);
                let pi_y = f64::from(lines[i].point.y);
                let pj_x = f64::from(lines[j].point.x);
                let pj_y = f64::from(lines[j].point.y);
                let determinant = di_x * dj_y - di_y * dj_x;
                let (pt_x, pt_y) = if determinant.abs() <= 1e-6 {
                    if di_x * dj_x + di_y * dj_y > 0.0 {
                        continue;
                    }
                    (0.5 * (pi_x + pj_x), 0.5 * (pi_y + pj_y))
                } else {
                    let s = (dj_x * (pi_y - pj_y) - dj_y * (pi_x - pj_x)) / determinant;
                    (pi_x + s * di_x, pi_y + s * di_y)
                };
                let raw_x = dj_x - di_x;
                let raw_y = dj_y - di_y;
                let raw_len = (raw_x * raw_x + raw_y * raw_y).sqrt();
                if raw_len <= f64::EPSILON {
                    continue;
                }
                let dir_x = raw_x / raw_len;
                let dir_y = raw_y / raw_len;
                // Store the point on the projected line closest to the origin so f32 conversion
                // preserves full precision even when lines[i] and lines[j] are nearly parallel.
                let dp = pt_x * dir_x + pt_y * dir_y;
                let perp_x = pt_x - dp * dir_x;
                let perp_y = pt_y - dp * dir_y;
                proj_lines.push(OrcaLine {
                    point: Vec2::new(perp_x as f32, perp_y as f32),
                    direction: Vec2::new(dir_x as f32, dir_y as f32),
                });
            }

            let temp = *result;
            let opt_dir = Vec2::new(-lines[i].direction.y, lines[i].direction.x);
            if linear_program_2(proj_lines, radius, opt_dir, true, result) < proj_lines.len() {
                *result = temp;
            }
            distance = det(lines[i].direction, lines[i].point - *result);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn orca_far_anchor_lp1_stays_within_radius() {
        let radius = 7.135_445_f32;
        let dir = Vec2::new(-0.492_069_36, 0.870_556);
        let far_point = Vec2::new(-1052.7345, 1850.9791);
        let lines = [OrcaLine {
            point: far_point,
            direction: dir,
        }];
        let mut res = Vec2::ZERO;
        assert!(linear_program_1(
            &lines,
            0,
            radius,
            Vec2::new(-dir.y, dir.x),
            true,
            &mut res
        ));
        assert!(
            res.length() <= radius + 1e-4,
            "far-anchor lp1 exceeded radius: {} > {}",
            res.length(),
            radius
        );
    }

    #[test]
    fn rvo2_fifty_agent_circle_swap_collision_free_convergence() {
        let mut crowd = NavCrowdManager::new();
        let count = 50usize;
        let circle_radius = 14.0f32;
        let mut goals = Vec::with_capacity(count);

        for i in 0..count {
            let angle = (i as f32 / count as f32) * TAU;
            let pos = Vec3::new(
                circle_radius * angle.cos(),
                0.0,
                circle_radius * angle.sin(),
            );
            let goal = Vec3::new(-pos.x, 0.0, -pos.z);
            let mut agent = CrowdAgent::new(i as u64, pos, 0.30, 2.5);
            agent.neighbor_dist = 10.0;
            agent.max_neighbors = 32;
            agent.time_horizon = 2.0;
            crowd.add_agent(agent);
            goals.push(goal);
        }

        let dt = 0.02f32;
        let mut min_pair_clearance = f32::INFINITY;
        for _step in 0..1100 {
            for (i, a) in crowd.agents.iter_mut().enumerate() {
                let to_goal = goals[i] - a.position;
                let dist = to_goal.length();
                if dist > 0.15 {
                    let dir = to_goal / dist;
                    // Deterministic pseudo-random symmetry-breaking perturbation (mirrors RVO2 Circle.cpp)
                    let hash = ((i as f32 * 12.9898).sin() * 43758.547).fract();
                    let jitter_angle = (hash - 0.5) * 0.04;
                    let (s, c) = jitter_angle.sin_cos();
                    let perturbed = Vec3::new(dir.x * c - dir.z * s, 0.0, dir.x * s + dir.z * c);
                    a.preferred_velocity = perturbed * a.max_speed.min(dist / dt);
                } else {
                    a.preferred_velocity = Vec3::ZERO;
                }
            }
            crowd.step(dt);

            for i in 0..count {
                for j in (i + 1)..count {
                    let d = crowd.agents[i].position.distance(crowd.agents[j].position);
                    let sum_r = crowd.agents[i].radius + crowd.agents[j].radius;
                    min_pair_clearance = min_pair_clearance.min(d - sum_r);
                }
            }
        }

        assert!(
            min_pair_clearance >= -0.05,
            "50 agents must swap antipodal circle positions without colliding (min clearance = {min_pair_clearance})"
        );
        for (i, a) in crowd.agents.iter().enumerate() {
            let err = a.position.distance(goals[i]);
            assert!(
                err < 0.5,
                "agent {i} failed to converge to antipodal goal (err = {err})"
            );
        }
    }

    #[test]
    fn polygon_wall_obstacle_steering() {
        let mut crowd = NavCrowdManager::new();
        let mut agent = CrowdAgent::new(1, Vec3::new(-4.0, 0.0, 0.5), 0.35, 3.0);
        agent.time_horizon_obst = 1.5;
        crowd.add_agent(agent);

        // Box wall centered at (0, 0) blocking direct path (-1..1 in X, -1.5..1.5 in Z)
        crowd.add_obstacle(NavigationObstacle3D::polygon(
            20,
            Vec3::ZERO,
            2.0,
            vec![
                Vec3::new(-1.0, 0.0, -1.5),
                Vec3::new(1.0, 0.0, -1.5),
                Vec3::new(1.0, 0.0, 1.5),
                Vec3::new(-1.0, 0.0, 1.5),
            ],
        ));

        let goal = Vec3::new(4.0, 0.0, 2.5);
        for _ in 0..160 {
            let to_goal = goal - crowd.agents[0].position;
            crowd.agents[0].preferred_velocity = if to_goal.length() > 0.1 {
                to_goal.normalize() * 3.0
            } else {
                Vec3::ZERO
            };
            crowd.step(0.05);
            let p = crowd.agents[0].position;
            let inside_wall = p.x > -1.0 && p.x < 1.0 && p.z > -1.5 && p.z < 1.5;
            assert!(!inside_wall, "agent clipped into polygon wall at {p:?}");
        }
        assert!(crowd.agents[0].position.distance(goal) < 0.5);
    }

    #[test]
    fn moving_obstacle_avoidance_and_layers() {
        let mut crowd = NavCrowdManager::new();
        let mut a = CrowdAgent::new(1, Vec3::new(-5.0, 0.0, 0.0), 0.4, 3.0);
        a.preferred_velocity = Vec3::new(3.0, 0.0, 0.0);
        a.avoidance_mask = NavigationLayers::from_bits(0b01);
        crowd.add_agent(a);

        // Obstacle on matching layer moving perpendicular across path
        crowd.add_obstacle(
            NavigationObstacle3D::cylinder(10, Vec3::new(0.0, 0.0, -3.0), 0.8, 2.0)
                .with_velocity(Vec3::new(0.0, 0.0, 1.8))
                .with_layers(NavigationLayers::from_bits(0b01)),
        );
        // Obstacle on non-matching layer right in front (must be ignored by bitmask!)
        crowd.add_obstacle(
            NavigationObstacle3D::cylinder(11, Vec3::new(-2.0, 0.0, 0.0), 0.6, 2.0)
                .with_layers(NavigationLayers::from_bits(0b10)),
        );

        let dt = 0.05;
        let mut min_clearance = f32::INFINITY;
        for _ in 0..80 {
            let to_goal = Vec3::new(5.0, 0.0, 0.0) - crowd.agents[0].position;
            crowd.agents[0].preferred_velocity = to_goal.normalize_or_zero() * 3.0;
            crowd.step(dt);
            let obst_vel = crowd.obstacles[0].velocity;
            crowd.obstacles[0].position += obst_vel * dt;
            let d = Vec2::new(crowd.agents[0].position.x, crowd.agents[0].position.z).distance(
                Vec2::new(crowd.obstacles[0].position.x, crowd.obstacles[0].position.z),
            );
            min_clearance = min_clearance.min(d - (0.4 + 0.8));
        }

        assert!(
            min_clearance >= -1e-3,
            "agent must avoid moving obstacle (clearance = {min_clearance})"
        );
        assert!(crowd.agents[0].position.x > 2.5);
    }

    #[test]
    fn off_mesh_navigation_link_one_way_and_bidirectional_with_layers() {
        let mut mesh = NavMesh3D::new();
        // Ground island (poly 0)
        mesh.add_polygon(vec![
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 0.0, 4.0],
            [0.0, 0.0, 4.0],
        ]);
        // Disconnected roof island at y = 4.0 (poly 1)
        mesh.add_polygon(vec![
            [6.0, 4.0, 0.0],
            [10.0, 4.0, 0.0],
            [10.0, 4.0, 4.0],
            [6.0, 4.0, 4.0],
        ]);

        let mut query = NavMapQuery::new(&mesh);
        query.add_link(
            NavigationLink3D::new(77, Vec3::new(3.5, 0.0, 2.0), Vec3::new(6.5, 4.0, 2.0))
                .with_bidirectional(false)
                .with_kind(NavLinkKind::Ladder)
                .with_layers(NavigationLayers::from_bits(0b10)),
        );

        // Wrong layer cannot take ladder
        assert!(
            query
                .find_path(
                    Vec3::new(1.0, 0.0, 2.0),
                    Vec3::new(9.0, 4.0, 2.0),
                    NavigationLayers::from_bits(0b01),
                )
                .is_none()
        );

        // Matching layer climbs ladder from ground to roof
        let path = query
            .find_path(
                Vec3::new(1.0, 0.0, 2.0),
                Vec3::new(9.0, 4.0, 2.0),
                NavigationLayers::from_bits(0b11),
            )
            .expect("path using off-mesh ladder link");
        assert!(path.waypoints.iter().any(|wp| matches!(
            wp,
            NavWaypoint::OffMeshLink {
                link_id: 77,
                kind: NavLinkKind::Ladder,
                ..
            }
        )));

        // One-way link forbids reverse roof -> ground
        assert!(
            query
                .find_path(
                    Vec3::new(9.0, 4.0, 2.0),
                    Vec3::new(1.0, 0.0, 2.0),
                    NavigationLayers::from_bits(0b11),
                )
                .is_none()
        );
    }

    #[test]
    fn nav_crowd_sanitizes_nan_inf_dt_and_agent_vectors() {
        let mut crowd = NavCrowdManager::new();
        let mut a1 = CrowdAgent::new(1, Vec3::new(f32::NAN, 0.0, f32::INFINITY), 0.5, 4.0);
        a1.velocity = Vec3::new(f32::INFINITY, 0.0, f32::NEG_INFINITY);
        a1.preferred_velocity = Vec3::new(f32::NAN, f32::NAN, 2.0);
        a1.neighbor_dist = f32::INFINITY;
        let mut a2 = CrowdAgent::new(2, Vec3::new(1.0, 0.0, 0.0), 0.5, 4.0);
        a2.preferred_velocity = Vec3::new(-1.0, 0.0, 0.0);
        crowd.add_agent(a1);
        crowd.add_agent(a2);

        crowd.step(f32::NAN);
        crowd.step(f32::INFINITY);
        crowd.step(0.05);

        for agent in &crowd.agents {
            assert!(
                agent.position.is_finite(),
                "position must stay finite: {:?}",
                agent.position
            );
            assert!(
                agent.velocity.is_finite(),
                "velocity must stay finite: {:?}",
                agent.velocity
            );
            assert!(
                agent.preferred_velocity.is_finite(),
                "preferred_velocity must stay finite"
            );
        }
    }

    #[test]
    fn nav_crowd_soa_zero_alloc_steady_state() {
        let mut crowd = NavCrowdManager::new();
        for i in 0..64 {
            let angle = (i as f32 / 64.0) * TAU;
            let pos = Vec3::new(10.0 * angle.cos(), 0.0, 10.0 * angle.sin());
            let mut agent = CrowdAgent::new(i as u64, pos, 0.35, 3.0);
            agent.preferred_velocity = (-pos).normalize_or_zero() * 2.5;
            crowd.add_agent(agent);
        }
        crowd.add_obstacle(NavigationObstacle3D::cylinder(999, Vec3::ZERO, 1.0, 2.0));

        // Warmup until buffers settle (including LP3 fallback when crossing near center)
        for _ in 0..40 {
            for a in &mut crowd.agents {
                a.preferred_velocity = (-a.position).normalize_or_zero() * 2.5;
            }
            crowd.step(0.02);
        }

        let snap_ptrs_caps = |s: &CrowdSoaScratch| {
            (
                (s.ids.as_ptr() as usize, s.ids.capacity()),
                (s.pos_xz.as_ptr() as usize, s.pos_xz.capacity()),
                (s.vel_xz.as_ptr() as usize, s.vel_xz.capacity()),
                (s.new_vel.as_ptr() as usize, s.new_vel.capacity()),
                (s.next_in_cell.as_ptr() as usize, s.next_in_cell.capacity()),
                (s.slot_keys.as_ptr() as usize, s.slot_keys.capacity()),
                (s.orca_lines.as_ptr() as usize, s.orca_lines.capacity()),
                (s.neighbors.as_ptr() as usize, s.neighbors.capacity()),
                (s.proj_lines.as_ptr() as usize, s.proj_lines.capacity()),
            )
        };
        let baseline = snap_ptrs_caps(&crowd.scratch);

        for _ in 0..100 {
            for a in &mut crowd.agents {
                a.preferred_velocity = (-a.position).normalize_or_zero() * 2.5;
            }
            crowd.step(0.02);
            assert_eq!(
                snap_ptrs_caps(&crowd.scratch),
                baseline,
                "steady-state NavCrowdManager::step must never reallocate SoA/scratch buffers"
            );
        }
    }
}
