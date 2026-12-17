//! UE 5.9 Chaos Destruction, XPBD Cloth & `raingame` Crush / Drainage (`destruction_cloth_crush`).
//!
//! Clean-room `MPL-2.0` physics implementations covering five tightly coupled gameplay systems:
//! 1. **Chaos Strain-Connectivity Destruction Graph** ([`StrainDestructionGraph`]):
//!    Mirrors UE 5.9 `FRigidClustering` / `FGeometryCollectionPhysicsProxy` /
//!    `FClusterUnionPhysicsProxy` with weighted internal [`StrainBond`]s, ground-anchored chunks,
//!    bond-severing impact propagation, and automatic BFS island detachment into dynamic
//!    [`ReleasedDebrisIsland`]s with conserved mass and secondary-impact shattering.
//! 2. **Vehicle Soft-Body Coachwork Crush & Latch Detachment** ([`CoachworkCrushRig`]):
//!    Clean-room upgrade of `j3games/raingame` (`crush.js`, `fracture.js`, `bumpers.js`,
//!    `mobility.js`) modeling 8 perimeter [`CrushZone`]s, elastic yield threshold, spillover
//!    strain, monotonic energy absorption, radiator/axle wear, and hinged panel latch states
//!    (`Latched` -> `Flapping` -> `Detached`).
//! 3. **XPBD Cloth, Cape & Geodesic LRA Solver** ([`XpbdClothMesh`]):
//!    Mirrors UE 5.9 `ChaosCloth` (`FXPBDSpringConstraints`, `FXPBDBendingConstraints`,
//!    `FXPBDLongRangeConstraints`, `FVelocityAndPressureField`, `FPBDSoftBodyCollisionConstraintBase`)
//!    with sub-stepped XPBD compliance constraints, Kim (2012) geodesic Long-Range Attachment
//!    tethers, two-sided quadratic triangle aerodynamics, and sphere/capsule collider push-out.
//! 4. **Pendulum Web-Swing & Point-Launch Traversal** ([`PendulumWebTether`]):
//!    Inspired by `j3games/spider-city` (`Player.js`): unilateral inextensible pendulum rope
//!    (slack freefall inside `rope_length`, zero-energy-gain radial projection at `rope_length`),
//!    reel-in pumping, release loft kick, and web-zip point-launch impulses.
//! 5. **Urban Storm-Drainage & Hydroplaning Runoff Grid** ([`StormDrainageGrid`],
//!    [`TireHydroplaneState`]):
//!    Inspired by `j3games/raingame` (`pavement.js`, `waterfield.js`, `drainage.test.js`):
//!    2D shallow-water crowned-street runoff with cloggable storm grates and NASA Horne dynamic
//!    tire hydroplaning traction degradation.

#![forbid(unsafe_code)]

use crate::PhysicsWorldState;
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

// ============================================================================
// 1. Chaos Strain-Connectivity Real-Time Destruction Graph
// ============================================================================

/// A pre-fractured rigid chunk node inside a [`StrainDestructionGraph`].
///
/// Mirrors an entry in UE 5.9 `Chaos::TPBDRigidClusteredParticles` (`bAnchored`,
/// mass, local bounds, and world-space centroid).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct FractureChunkNode {
    /// Unique identifier for this chunk node.
    pub id: u32,
    /// Current world-space centroid of the chunk.
    pub position: Vec3,
    /// Conservative local half-extents in meters.
    pub half_extents: Vec3,
    /// Chunk mass in kilograms.
    pub mass_kg: f32,
    /// Whether this chunk is bolted to static ground/world geometry.
    pub anchored: bool,
}

impl FractureChunkNode {
    /// Construct a new pre-fractured chunk node.
    #[must_use]
    pub const fn new(
        id: u32,
        position: Vec3,
        half_extents: Vec3,
        mass_kg: f32,
        anchored: bool,
    ) -> Self {
        Self {
            id,
            position,
            half_extents,
            mass_kg: if mass_kg > 0.0 { mass_kg } else { 0.0 },
            anchored,
        }
    }

    /// Surface area proxy (`m^2`) derived from the chunk's oriented bounding box.
    #[must_use]
    pub fn surface_area(&self) -> f32 {
        let hx = self.half_extents.x.max(0.0);
        let hy = self.half_extents.y.max(0.0);
        let hz = self.half_extents.z.max(0.0);
        8.0 * (hx * hy + hy * hz + hz * hx)
    }
}

/// Weighted internal structural connection between two [`FractureChunkNode`]s.
///
/// Mirrors `Chaos::TConnectivityEdge` with accumulated strain and break threshold.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct StrainBond {
    /// First chunk ID.
    pub chunk_a: u32,
    /// Second chunk ID.
    pub chunk_b: u32,
    /// Maximum accumulated strain impulse (`N*s`) before the bond severs.
    pub max_strain_impulse: f32,
    /// Contact cross-sectional area (`m^2`) used for area-weighted centroid and strain sharing.
    pub area: f32,
    /// Accumulated strain impulse sustained so far.
    pub accumulated_strain: f32,
    /// Whether this bond is still structurally intact.
    pub intact: bool,
}

impl StrainBond {
    /// Construct a new intact structural bond between `chunk_a` and `chunk_b`.
    #[must_use]
    pub const fn new(chunk_a: u32, chunk_b: u32, max_strain_impulse: f32, area: f32) -> Self {
        Self {
            chunk_a,
            chunk_b,
            max_strain_impulse: if max_strain_impulse > 0.0 {
                max_strain_impulse
            } else {
                1.0
            },
            area: if area > 0.0 { area } else { 1.0 },
            accumulated_strain: 0.0,
            intact: true,
        }
    }
}

/// A coherent dynamic rigid-body island detached from static anchors.
///
/// Mirrors an internal cluster promoted by `Chaos::FRigidClustering::CreateClustersFromNewIslands`
/// or released individual chunks, retaining surviving internal bonds so later impacts can shatter
/// the island into smaller fragments.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ReleasedDebrisIsland {
    /// Deterministic monotonic island identifier.
    pub island_id: u32,
    /// Sorted list of member chunk IDs in this connected island.
    pub chunk_ids: Vec<u32>,
    /// Combined mass of all member chunks in kilograms.
    pub mass_kg: f32,
    /// Mass-weighted center of mass in world coordinates.
    pub center_of_mass: Vec3,
    /// Surface- and bond-area-weighted centroid in world coordinates.
    pub area_weighted_center: Vec3,
    /// Inherited / accumulated linear velocity (`m/s`).
    pub linear_velocity: Vec3,
    /// Inherited / accumulated angular velocity (`rad/s`).
    pub angular_velocity: Vec3,
    /// Conservative axis-aligned half-extents enclosing all member chunks.
    pub bounding_half_extents: Vec3,
}

/// Telemetry returned by [`StrainDestructionGraph::apply_impact_impulse`].
#[derive(Clone, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct StrainImpactReceipt {
    /// Number of bonds severed during this impact.
    pub bonds_severed: usize,
    /// IDs of newly created or split [`ReleasedDebrisIsland`]s.
    pub newly_released_island_ids: Vec<u32>,
    /// Count of chunks remaining connected to at least one static anchor.
    pub anchored_chunk_count: usize,
    /// Total active dynamic islands after the solve.
    pub active_island_count: usize,
}

/// Deterministic Chaos-style strain-connectivity destruction graph.
///
/// Tracks pre-fractured chunks, weighted internal [`StrainBond`]s, static anchor connectivity,
/// and dynamic [`ReleasedDebrisIsland`]s with exact mass conservation across arbitrary cascades
/// of impacts.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StrainDestructionGraph {
    chunks: Vec<FractureChunkNode>,
    id_to_index: BTreeMap<u32, usize>,
    bonds: Vec<StrainBond>,
    chunk_to_island: Vec<Option<u32>>,
    islands: Vec<ReleasedDebrisIsland>,
    next_island_id: u32,
}

impl StrainDestructionGraph {
    /// Create an empty destruction graph.
    #[must_use]
    pub fn new() -> Self {
        Self {
            chunks: Vec::new(),
            id_to_index: BTreeMap::new(),
            bonds: Vec::new(),
            chunk_to_island: Vec::new(),
            islands: Vec::new(),
            next_island_id: 1,
        }
    }

    /// Add or replace a pre-fractured chunk node in the graph.
    pub fn add_chunk(&mut self, chunk: FractureChunkNode) {
        if let Some(&idx) = self.id_to_index.get(&chunk.id) {
            self.chunks[idx] = chunk;
        } else {
            let idx = self.chunks.len();
            self.chunks.push(chunk);
            self.chunk_to_island.push(None);
            self.id_to_index.insert(chunk.id, idx);
        }
    }

    /// Add an internal [`StrainBond`] connecting two existing chunks.
    ///
    /// Returns `false` if `chunk_a == chunk_b` or either chunk ID does not exist.
    pub fn add_bond(&mut self, bond: StrainBond) -> bool {
        if bond.chunk_a == bond.chunk_b
            || !self.id_to_index.contains_key(&bond.chunk_a)
            || !self.id_to_index.contains_key(&bond.chunk_b)
        {
            return false;
        }
        self.bonds.push(bond);
        true
    }

    /// Read-only slice of all chunks.
    #[must_use]
    pub fn chunks(&self) -> &[FractureChunkNode] {
        &self.chunks
    }

    /// Look up a chunk by ID.
    #[must_use]
    pub fn chunk(&self, id: u32) -> Option<&FractureChunkNode> {
        self.id_to_index.get(&id).map(|&idx| &self.chunks[idx])
    }

    /// Read-only slice of all strain bonds.
    #[must_use]
    pub fn bonds(&self) -> &[StrainBond] {
        &self.bonds
    }

    /// Read-only slice of active dynamic debris islands.
    #[must_use]
    pub fn released_islands(&self) -> &[ReleasedDebrisIsland] {
        &self.islands
    }

    /// Total initial/current mass across every chunk in the graph (`kg`).
    #[must_use]
    pub fn total_mass(&self) -> f32 {
        self.chunks.iter().map(|c| c.mass_kg).sum()
    }

    /// Combined mass (`kg`) of all chunks currently connected to static ground anchors.
    #[must_use]
    pub fn anchored_mass(&self) -> f32 {
        self.chunks
            .iter()
            .zip(&self.chunk_to_island)
            .filter(|(_, island)| island.is_none())
            .map(|(c, _)| c.mass_kg)
            .sum()
    }

    /// Apply a radial/point impact impulse at `impact_point`, severing over-strained bonds within
    /// `radius`, running connected-component BFS from `anchored` chunks, and releasing or
    /// further shattering disconnected [`ReleasedDebrisIsland`]s.
    pub fn apply_impact_impulse(
        &mut self,
        impact_point: Vec3,
        impulse: Vec3,
        radius: f32,
    ) -> StrainImpactReceipt {
        let impulse_mag = impulse.length();
        if !impact_point.is_finite()
            || !impulse.is_finite()
            || !radius.is_finite()
            || radius <= 0.0
            || impulse_mag <= 0.0
            || self.chunks.is_empty()
        {
            return StrainImpactReceipt {
                bonds_severed: 0,
                newly_released_island_ids: Vec::new(),
                anchored_chunk_count: self
                    .chunk_to_island
                    .iter()
                    .filter(|slot| slot.is_none())
                    .count(),
                active_island_count: self.islands.len(),
            };
        }

        // Snapshot previous island velocities keyed by chunk index so surviving sub-islands inherit
        // prior momentum when split again.
        let mut prior_vel_by_chunk = vec![Vec3::ZERO; self.chunks.len()];
        let mut prior_ang_by_chunk = vec![Vec3::ZERO; self.chunks.len()];
        for island in &self.islands {
            for &cid in &island.chunk_ids {
                if let Some(&idx) = self.id_to_index.get(&cid) {
                    prior_vel_by_chunk[idx] = island.linear_velocity;
                    prior_ang_by_chunk[idx] = island.angular_velocity;
                }
            }
        }
        let had_island_before: Vec<bool> =
            self.chunk_to_island.iter().map(Option::is_some).collect();

        // Phase 1: Distribute impulse strain across intact bonds inside `radius` and sever failed
        // bonds (plus one-hop shock propagation proportional to bond area).
        let mut bonds_severed = 0usize;
        let mut newly_broken_bonds: Vec<(usize, f32)> = Vec::new();
        for (bond_idx, bond) in self.bonds.iter_mut().enumerate() {
            if !bond.intact {
                continue;
            }
            let (Some(&idx_a), Some(&idx_b)) = (
                self.id_to_index.get(&bond.chunk_a),
                self.id_to_index.get(&bond.chunk_b),
            ) else {
                continue;
            };
            let pos_a = self.chunks[idx_a].position;
            let pos_b = self.chunks[idx_b].position;
            let dist = point_to_segment_distance(impact_point, pos_a, pos_b);
            if dist < radius {
                let falloff = (1.0 - dist / radius).clamp(0.0, 1.0);
                bond.accumulated_strain += impulse_mag * falloff;
                if bond.accumulated_strain >= bond.max_strain_impulse {
                    bond.intact = false;
                    bonds_severed += 1;
                    let excess = (bond.accumulated_strain - bond.max_strain_impulse).max(0.0);
                    newly_broken_bonds.push((bond_idx, excess));
                }
            }
        }

        // Propagate 25% of excess break strain to adjacent intact bonds weighted by area.
        if !newly_broken_bonds.is_empty() {
            let adjacency = self.build_intact_bond_adjacency();
            let mut extra_strain = vec![0.0_f32; self.bonds.len()];
            for &(broken_idx, excess) in &newly_broken_bonds {
                if excess <= 0.0 {
                    continue;
                }
                let bond = &self.bonds[broken_idx];
                for chunk_id in [bond.chunk_a, bond.chunk_b] {
                    if let Some(&cidx) = self.id_to_index.get(&chunk_id) {
                        let neighbor_bonds = &adjacency[cidx];
                        let total_area: f32 = neighbor_bonds
                            .iter()
                            .map(|&(b_i, _)| self.bonds[b_i].area)
                            .sum();
                        if total_area > 1e-6 {
                            for &(b_i, _) in neighbor_bonds {
                                let share = 0.25 * excess * (self.bonds[b_i].area / total_area);
                                extra_strain[b_i] += share;
                            }
                        }
                    }
                }
            }
            for (b_i, add) in extra_strain.into_iter().enumerate() {
                if add > 0.0 && self.bonds[b_i].intact {
                    self.bonds[b_i].accumulated_strain += add;
                    if self.bonds[b_i].accumulated_strain >= self.bonds[b_i].max_strain_impulse {
                        self.bonds[b_i].intact = false;
                        bonds_severed += 1;
                    }
                }
            }
        }

        // Phase 2: BFS from all statically anchored chunks across surviving intact bonds.
        let n = self.chunks.len();
        let adjacency = self.build_intact_bond_adjacency();
        let mut is_anchored_connected = vec![false; n];
        let mut queue = VecDeque::with_capacity(n);

        for (idx, chunk) in self.chunks.iter().enumerate() {
            if chunk.anchored {
                is_anchored_connected[idx] = true;
                queue.push_back(idx);
            }
        }

        while let Some(u) = queue.pop_front() {
            for &(_, v) in &adjacency[u] {
                if !is_anchored_connected[v] {
                    is_anchored_connected[v] = true;
                    queue.push_back(v);
                }
            }
        }

        // Phase 3: Group all unanchored chunks into connected components (`ReleasedDebrisIsland`).
        let mut visited = is_anchored_connected.clone();
        let mut new_islands: Vec<ReleasedDebrisIsland> = Vec::new();
        let mut newly_released_ids: Vec<u32> = Vec::new();
        let mut new_chunk_to_island = vec![None; n];

        for start in 0..n {
            if visited[start] {
                continue;
            }
            let mut comp: Vec<usize> = Vec::new();
            visited[start] = true;
            queue.push_back(start);
            while let Some(u) = queue.pop_front() {
                comp.push(u);
                for &(_, v) in &adjacency[u] {
                    if !visited[v] {
                        visited[v] = true;
                        queue.push_back(v);
                    }
                }
            }

            comp.sort_unstable_by_key(|&idx| self.chunks[idx].id);

            // Preserve the old island_id if the component is unchanged; otherwise mint a fresh ID.
            let prev_id = self.chunk_to_island[comp[0]];
            let unchanged_existing = prev_id.is_some()
                && comp.iter().all(|&i| self.chunk_to_island[i] == prev_id)
                && self
                    .islands
                    .iter()
                    .find(|isl| Some(isl.island_id) == prev_id)
                    .is_some_and(|isl| isl.chunk_ids.len() == comp.len());

            let island_id = if unchanged_existing {
                prev_id.unwrap_or_else(|| self.alloc_island_id())
            } else {
                let id = self.alloc_island_id();
                newly_released_ids.push(id);
                id
            };

            let snapshot = IslandBuildContext {
                impact_point,
                impulse,
                radius,
                prior_vel_by_chunk: &prior_vel_by_chunk,
                prior_ang_by_chunk: &prior_ang_by_chunk,
                had_island_before: &had_island_before,
            };
            let island = self.build_island_from_component(island_id, &comp, &snapshot);
            for &idx in &comp {
                new_chunk_to_island[idx] = Some(island_id);
            }
            new_islands.push(island);
        }

        self.chunk_to_island = new_chunk_to_island;
        self.islands = new_islands;

        let anchored_chunk_count = is_anchored_connected.iter().filter(|&&a| a).count();
        StrainImpactReceipt {
            bonds_severed,
            newly_released_island_ids: newly_released_ids,
            anchored_chunk_count,
            active_island_count: self.islands.len(),
        }
    }

    /// Advance all dynamic [`ReleasedDebrisIsland`]s under gravity, keeping member chunk world
    /// positions synchronized so subsequent impacts hit islands at their displaced coordinates.
    pub fn step_islands(&mut self, dt_seconds: f32, gravity: Vec3) {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() || !gravity.is_finite() {
            return;
        }
        for island in &mut self.islands {
            island.linear_velocity += gravity * dt_seconds;
            let delta = island.linear_velocity * dt_seconds;
            island.center_of_mass += delta;
            island.area_weighted_center += delta;
            for &cid in &island.chunk_ids {
                if let Some(&idx) = self.id_to_index.get(&cid) {
                    self.chunks[idx].position += delta;
                }
            }
        }
    }

    fn alloc_island_id(&mut self) -> u32 {
        let id = self.next_island_id;
        self.next_island_id = self.next_island_id.saturating_add(1);
        id
    }

    /// Returns per-chunk adjacency entries `(bond_index, neighbor_chunk_index)` for intact bonds.
    fn build_intact_bond_adjacency(&self) -> Vec<Vec<(usize, usize)>> {
        let mut adj = vec![Vec::new(); self.chunks.len()];
        for (bond_idx, bond) in self.bonds.iter().enumerate() {
            if !bond.intact {
                continue;
            }
            if let (Some(&ia), Some(&ib)) = (
                self.id_to_index.get(&bond.chunk_a),
                self.id_to_index.get(&bond.chunk_b),
            ) {
                adj[ia].push((bond_idx, ib));
                adj[ib].push((bond_idx, ia));
            }
        }
        adj
    }

    fn build_island_from_component(
        &self,
        island_id: u32,
        comp: &[usize],
        ctx: &IslandBuildContext<'_>,
    ) -> ReleasedDebrisIsland {
        let impact_point = ctx.impact_point;
        let impulse = ctx.impulse;
        let radius = ctx.radius;
        let prior_vel_by_chunk = ctx.prior_vel_by_chunk;
        let prior_ang_by_chunk = ctx.prior_ang_by_chunk;
        let had_island_before = ctx.had_island_before;
        let mut total_mass = 0.0_f32;
        let mut weighted_pos = Vec3::ZERO;
        let mut total_area = 0.0_f32;
        let mut area_pos = Vec3::ZERO;
        let mut geom_sum = Vec3::ZERO;
        let mut min_pt = Vec3::splat(f32::INFINITY);
        let mut max_pt = Vec3::splat(f32::NEG_INFINITY);
        let mut chunk_ids = Vec::with_capacity(comp.len());

        // Precompute incident intact bond area per chunk for area-weighted CoM.
        let mut incident_bond_area = vec![0.0_f32; comp.len()];
        let comp_set: BTreeSet<u32> = comp.iter().map(|&i| self.chunks[i].id).collect();
        for bond in &self.bonds {
            if bond.intact && comp_set.contains(&bond.chunk_a) && comp_set.contains(&bond.chunk_b) {
                for (local_i, &cidx) in comp.iter().enumerate() {
                    let cid = self.chunks[cidx].id;
                    if cid == bond.chunk_a || cid == bond.chunk_b {
                        incident_bond_area[local_i] += 0.5 * bond.area;
                    }
                }
            }
        }

        for (local_i, &cidx) in comp.iter().enumerate() {
            let c = &self.chunks[cidx];
            chunk_ids.push(c.id);
            total_mass += c.mass_kg;
            weighted_pos += c.position * c.mass_kg;
            let area_w = c.surface_area() + incident_bond_area[local_i];
            total_area += area_w;
            area_pos += c.position * area_w;
            geom_sum += c.position;
            min_pt = min_pt.min(c.position - c.half_extents);
            max_pt = max_pt.max(c.position + c.half_extents);
        }

        let inv_count = 1.0 / (comp.len().max(1) as f32);
        let center_of_mass = if total_mass > 1e-6 {
            weighted_pos / total_mass
        } else {
            geom_sum * inv_count
        };
        let area_weighted_center = if total_area > 1e-6 {
            area_pos / total_area
        } else {
            center_of_mass
        };
        let bounding_half_extents = ((max_pt - min_pt) * 0.5).max(Vec3::ZERO);

        // Inherit prior velocity (mass-averaged if sub-islands merged/split) + radial impact eject.
        let mut base_vel = Vec3::ZERO;
        let mut base_ang = Vec3::ZERO;
        let mut prior_mass = 0.0_f32;
        for &cidx in comp {
            if had_island_before[cidx] {
                let m = self.chunks[cidx].mass_kg.max(1e-3);
                base_vel += prior_vel_by_chunk[cidx] * m;
                base_ang += prior_ang_by_chunk[cidx] * m;
                prior_mass += m;
            }
        }
        if prior_mass > 1e-6 {
            base_vel /= prior_mass;
            base_ang /= prior_mass;
        }

        let mut net_impulse = Vec3::ZERO;
        let mut net_torque = Vec3::ZERO;
        let mut inertia_scalar = 0.0_f32;
        let mut hit_any_chunk = false;

        for &cidx in comp {
            let c = &self.chunks[cidx];
            let d = point_to_aabb_distance(impact_point, c.position, c.half_extents);
            if d < radius {
                let falloff = (1.0 - d / radius).clamp(0.0, 1.0);
                let chunk_imp = impulse * falloff;
                net_impulse += chunk_imp;
                let r = c.position - center_of_mass;
                net_torque += r.cross(chunk_imp);
                hit_any_chunk = true;
            }
            let r_sq = (c.position - center_of_mass).length_squared();
            let box_i = c.mass_kg * (c.half_extents.length_squared() * 0.6667 + r_sq);
            inertia_scalar += box_i;
        }

        // If the impact severed an anchor boundary slightly outside chunk radii, give a small
        // residual eject kick toward the island from the impact point.
        if !hit_any_chunk {
            let d_com = (center_of_mass - impact_point).length();
            if d_com < radius * 2.5 {
                let residual_falloff = 0.15 * (1.0 - d_com / (radius * 2.5)).clamp(0.0, 1.0);
                net_impulse += impulse * residual_falloff;
            }
        }

        let eff_mass = total_mass.max(1e-3);
        let eff_inertia = inertia_scalar.max(1e-3);

        ReleasedDebrisIsland {
            island_id,
            chunk_ids,
            mass_kg: total_mass,
            center_of_mass,
            area_weighted_center,
            linear_velocity: base_vel + net_impulse / eff_mass,
            angular_velocity: base_ang + net_torque / eff_inertia,
            bounding_half_extents,
        }
    }
}

struct IslandBuildContext<'a> {
    impact_point: Vec3,
    impulse: Vec3,
    radius: f32,
    prior_vel_by_chunk: &'a [Vec3],
    prior_ang_by_chunk: &'a [Vec3],
    had_island_before: &'a [bool],
}

#[inline]
fn point_to_segment_distance(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-8 {
        return (p - a).length();
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let closest = a + ab * t;
    (p - closest).length()
}

#[inline]
fn point_to_aabb_distance(p: Vec3, center: Vec3, half_extents: Vec3) -> f32 {
    let min = center - half_extents;
    let max = center + half_extents;
    let clamped = p.clamp(min, max);
    (p - clamped).length()
}

// ============================================================================
// 2. Vehicle Soft-Body Coachwork Crush & Latch Detachment (RainGame Upgrade)
// ============================================================================

/// Eight perimeter crush zones around a vehicle's chassis.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Debug, Serialize, Deserialize)]
pub enum CrushZone {
    FrontLeft = 0,
    FrontCenter = 1,
    FrontRight = 2,
    SideLeft = 3,
    SideRight = 4,
    RearLeft = 5,
    RearCenter = 6,
    RearRight = 7,
}

impl CrushZone {
    /// Canonical slice of all 8 perimeter crush zones.
    pub const ALL: [Self; 8] = [
        Self::FrontLeft,
        Self::FrontCenter,
        Self::FrontRight,
        Self::SideLeft,
        Self::SideRight,
        Self::RearLeft,
        Self::RearCenter,
        Self::RearRight,
    ];

    /// Array index in `0..8`.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Outward local unit normal of this crush zone (`-Z` forward, `+X` right, `+Y` up).
    #[must_use]
    pub fn outward_normal(self) -> Vec3 {
        match self {
            Self::FrontLeft => Vec3::new(-0.5, 0.1, -0.86).normalize(),
            Self::FrontCenter => Vec3::new(0.0, 0.1, -1.0).normalize(),
            Self::FrontRight => Vec3::new(0.5, 0.1, -0.86).normalize(),
            Self::SideLeft => Vec3::NEG_X,
            Self::SideRight => Vec3::X,
            Self::RearLeft => Vec3::new(-0.5, 0.1, 0.86).normalize(),
            Self::RearCenter => Vec3::new(0.0, 0.1, 1.0).normalize(),
            Self::RearRight => Vec3::new(0.5, 0.1, 0.86).normalize(),
        }
    }

    /// Neighboring crush zones receiving spillover strain during plastic collapse.
    #[must_use]
    pub const fn adjacent_zones(self) -> &'static [Self] {
        match self {
            Self::FrontLeft => &[Self::FrontCenter, Self::SideLeft],
            Self::FrontCenter => &[Self::FrontLeft, Self::FrontRight],
            Self::FrontRight => &[Self::FrontCenter, Self::SideRight],
            Self::SideLeft => &[Self::FrontLeft, Self::RearLeft],
            Self::SideRight => &[Self::FrontRight, Self::RearRight],
            Self::RearLeft => &[Self::RearCenter, Self::SideLeft],
            Self::RearCenter => &[Self::RearLeft, Self::RearRight],
            Self::RearRight => &[Self::RearCenter, Self::SideRight],
        }
    }
}

/// Hinged or bolted exterior body panels that progressively unlatch and detach.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Debug, Serialize, Deserialize)]
pub enum CoachworkPanel {
    Hood = 0,
    Trunk = 1,
    BumperFront = 2,
    BumperRear = 3,
    DoorLeft = 4,
    DoorRight = 5,
}

impl CoachworkPanel {
    /// Canonical slice of all 6 hinged/detachable coachwork panels.
    pub const ALL: [Self; 6] = [
        Self::Hood,
        Self::Trunk,
        Self::BumperFront,
        Self::BumperRear,
        Self::DoorLeft,
        Self::DoorRight,
    ];

    /// Array index in `0..6`.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Zone-to-panel coupling weights driving latch fatigue.
    #[must_use]
    const fn coupling_weights(self) -> &'static [(CrushZone, f32)] {
        match self {
            Self::Hood => &[
                (CrushZone::FrontCenter, 0.85),
                (CrushZone::FrontLeft, 0.35),
                (CrushZone::FrontRight, 0.35),
            ],
            Self::Trunk => &[
                (CrushZone::RearCenter, 0.85),
                (CrushZone::RearLeft, 0.35),
                (CrushZone::RearRight, 0.35),
            ],
            Self::BumperFront => &[
                (CrushZone::FrontCenter, 0.80),
                (CrushZone::FrontLeft, 0.45),
                (CrushZone::FrontRight, 0.45),
            ],
            Self::BumperRear => &[
                (CrushZone::RearCenter, 0.80),
                (CrushZone::RearLeft, 0.45),
                (CrushZone::RearRight, 0.45),
            ],
            Self::DoorLeft => &[
                (CrushZone::SideLeft, 0.95),
                (CrushZone::FrontLeft, 0.20),
                (CrushZone::RearLeft, 0.20),
            ],
            Self::DoorRight => &[
                (CrushZone::SideRight, 0.95),
                (CrushZone::FrontRight, 0.20),
                (CrushZone::RearRight, 0.20),
            ],
        }
    }

    /// Local outward eject direction when the panel tears free.
    #[must_use]
    fn eject_direction(self) -> Vec3 {
        match self {
            Self::Hood => Vec3::new(0.0, 0.85, -0.52).normalize(),
            Self::Trunk => Vec3::new(0.0, 0.82, 0.57).normalize(),
            Self::BumperFront => Vec3::new(0.0, 0.25, -0.97).normalize(),
            Self::BumperRear => Vec3::new(0.0, 0.25, 0.97).normalize(),
            Self::DoorLeft => Vec3::new(-0.92, 0.38, 0.0).normalize(),
            Self::DoorRight => Vec3::new(0.92, 0.38, 0.0).normalize(),
        }
    }
}

/// Progressive latch state of a [`CoachworkPanel`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum PanelLatchState {
    /// Panel latch is intact and flush with the body.
    Latched,
    /// Primary latch failed; panel swings on its hinge under vehicle acceleration and wind.
    Flapping {
        hinge_angle_rad: f32,
        hinge_angular_vel: f32,
    },
    /// Hinge sheared off; panel detached as physical debris with an initial eject velocity.
    Detached {
        eject_velocity: Vec3,
        eject_angular_vel: Vec3,
    },
}

/// Per-zone elasto-plastic crush deformation state.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CrushZoneState {
    pub zone: CrushZone,
    /// Transient elastic spring compression (`m`) that rebounds back to `0.0`.
    pub elastic_deflection_m: f32,
    /// Permanent plastic inward crush depth (`m`) in `[0.0, max_crush_m]`.
    pub plastic_dent_m: f32,
    /// Normalized plastic crush ratio (`0.0..=1.0`).
    pub normalized_crush: f32,
    /// Cumulative plastic energy absorbed by this zone (`J`).
    pub absorbed_energy_j: f32,
}

/// Runtime state of a single [`CoachworkPanel`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CoachworkPanelState {
    pub panel: CoachworkPanel,
    /// Remaining latch health (`1.0` = pristine, `0.0` = detached).
    pub latch_integrity: f32,
    /// Current latch/hinge state.
    pub latch_state: PanelLatchState,
}

/// Tuning parameters for [`CoachworkCrushRig`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CoachworkCrushConfig {
    /// Maximum inward plastic crush depth per zone (`m`).
    pub max_crush_m: f32,
    /// Minimum impact energy (`J`) required to exceed elastic yield and leave permanent dent.
    pub elastic_yield_energy_j: f32,
    /// Plastic crush energy per meter of permanent inward deflection (`J/m`).
    pub crush_stiffness_j_per_m: f32,
    /// Fraction of plastic energy spilled into each adjacent zone (`0.0..1.0`).
    pub neighbor_spillover: f32,
    /// Latch integrity below which a panel enters `Flapping`.
    pub flapping_threshold: f32,
    /// Energy scale (`J`) representing full latch shear (`1.0` integrity loss).
    pub latch_shear_energy_j: f32,
}

impl Default for CoachworkCrushConfig {
    fn default() -> Self {
        Self {
            max_crush_m: 0.68,
            elastic_yield_energy_j: 2_500.0,
            crush_stiffness_j_per_m: 38_000.0,
            neighbor_spillover: 0.30,
            flapping_threshold: 0.55,
            latch_shear_energy_j: 32_000.0,
        }
    }
}

/// Result returned by [`CoachworkCrushRig::apply_impact`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CoachworkImpactOutcome {
    pub hit_zone: CrushZone,
    pub exceeded_elastic_yield: bool,
    pub kinetic_energy_absorbed_j: f32,
    pub plastic_dent_delta_m: f32,
    pub newly_flapping_panels: Vec<CoachworkPanel>,
    pub newly_detached_panels: Vec<CoachworkPanel>,
}

/// Soft-body vehicle coachwork crush & panel latch rig (`raingame/crush.js` + `bumpers.js` upgrade).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CoachworkCrushRig {
    pub config: CoachworkCrushConfig,
    zones: [CrushZoneState; 8],
    panels: [CoachworkPanelState; 6],
    /// Radiator cooling efficiency (`1.0` = intact, `0.0` = punctured/stalled).
    pub radiator_integrity: f32,
    /// Front axle / steering alignment health (`1.0` = straight, `0.0` = sheared).
    pub front_axle_integrity: f32,
    /// Rear axle health (`1.0` = straight, `0.0` = sheared).
    pub rear_axle_integrity: f32,
    /// Monotonically increasing total kinetic energy absorbed by body deformation (`J`).
    pub total_absorbed_energy_j: f32,
}

impl Default for CoachworkCrushRig {
    fn default() -> Self {
        Self::new(CoachworkCrushConfig::default())
    }
}

impl CoachworkCrushRig {
    /// Construct a pristine [`CoachworkCrushRig`] with zero crush and all latches intact.
    #[must_use]
    pub fn new(config: CoachworkCrushConfig) -> Self {
        let zones = CrushZone::ALL.map(|zone| CrushZoneState {
            zone,
            elastic_deflection_m: 0.0,
            plastic_dent_m: 0.0,
            normalized_crush: 0.0,
            absorbed_energy_j: 0.0,
        });
        let panels = CoachworkPanel::ALL.map(|panel| CoachworkPanelState {
            panel,
            latch_integrity: 1.0,
            latch_state: PanelLatchState::Latched,
        });
        Self {
            config,
            zones,
            panels,
            radiator_integrity: 1.0,
            front_axle_integrity: 1.0,
            rear_axle_integrity: 1.0,
            total_absorbed_energy_j: 0.0,
        }
    }

    /// Read-only state of a specific [`CrushZone`].
    #[must_use]
    pub const fn zone(&self, zone: CrushZone) -> &CrushZoneState {
        &self.zones[zone.index()]
    }

    /// Read-only slice of all 8 crush zones.
    #[must_use]
    pub const fn zones(&self) -> &[CrushZoneState; 8] {
        &self.zones
    }

    /// Read-only state of a specific [`CoachworkPanel`].
    #[must_use]
    pub const fn panel(&self, panel: CoachworkPanel) -> &CoachworkPanelState {
        &self.panels[panel.index()]
    }

    /// Read-only slice of all 6 panels.
    #[must_use]
    pub const fn panels(&self) -> &[CoachworkPanelState; 6] {
        &self.panels
    }

    /// Restore the vehicle body, latches, radiator, and axles back to factory state.
    pub fn repair(&mut self) {
        *self = Self::new(self.config);
    }

    /// Resolve a collision impact of `impact_energy_j` Joules at `zone`.
    ///
    /// - Sub-yield impacts (`impact_energy_j <= elastic_yield_energy_j`) create only transient
    ///   `elastic_deflection_m` that rebounds to `0.0` with **zero** permanent `plastic_dent_m`.
    /// - Super-yield impacts convert excess energy into permanent plastic dent, spill strain into
    ///   adjacent zones, degrade radiator/axles, and progress panel latches (`Latched` ->
    ///   `Flapping` -> `Detached`).
    pub fn apply_impact(
        &mut self,
        zone: CrushZone,
        impact_energy_j: f32,
        impact_impulse_dir: Vec3,
    ) -> CoachworkImpactOutcome {
        if !impact_energy_j.is_finite() || impact_energy_j <= 0.0 {
            return CoachworkImpactOutcome {
                hit_zone: zone,
                exceeded_elastic_yield: false,
                kinetic_energy_absorbed_j: 0.0,
                plastic_dent_delta_m: 0.0,
                newly_flapping_panels: Vec::new(),
                newly_detached_panels: Vec::new(),
            };
        }

        let elastic_cap = self.config.elastic_yield_energy_j.max(0.0);
        let elastic_ratio = (impact_energy_j / elastic_cap.max(1.0)).min(1.0);
        self.zones[zone.index()].elastic_deflection_m =
            (self.zones[zone.index()].elastic_deflection_m + 0.05 * elastic_ratio).min(0.14);

        if impact_energy_j <= elastic_cap {
            return CoachworkImpactOutcome {
                hit_zone: zone,
                exceeded_elastic_yield: false,
                kinetic_energy_absorbed_j: 0.0,
                plastic_dent_delta_m: 0.0,
                newly_flapping_panels: Vec::new(),
                newly_detached_panels: Vec::new(),
            };
        }

        let plastic_energy = impact_energy_j - elastic_cap;
        let neighbors = zone.adjacent_zones();
        let spillover = self.config.neighbor_spillover.clamp(0.0, 0.49);
        let primary_share = 1.0 - spillover;
        let per_neighbor_share = if neighbors.is_empty() {
            0.0
        } else {
            spillover / (neighbors.len() as f32)
        };

        let mut absorbed_this_hit = 0.0_f32;
        let primary_before = self.zones[zone.index()].plastic_dent_m;
        absorbed_this_hit += self.deform_zone(zone, plastic_energy * primary_share);
        let primary_delta = self.zones[zone.index()].plastic_dent_m - primary_before;

        for &adj in neighbors {
            absorbed_this_hit += self.deform_zone(adj, plastic_energy * per_neighbor_share);
        }

        self.total_absorbed_energy_j += absorbed_this_hit;
        self.update_mechanical_wear();

        let (newly_flapping_panels, newly_detached_panels) =
            self.update_panel_latches(zone, plastic_energy, impact_impulse_dir);

        CoachworkImpactOutcome {
            hit_zone: zone,
            exceeded_elastic_yield: true,
            kinetic_energy_absorbed_j: absorbed_this_hit,
            plastic_dent_delta_m: primary_delta,
            newly_flapping_panels,
            newly_detached_panels,
        }
    }

    /// Advance transient elastic rebound and flapping panel hinge dynamics over `dt_seconds`.
    pub fn step(&mut self, dt_seconds: f32, vehicle_forward_speed_mps: f32) {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return;
        }
        let decay = (-9.0 * dt_seconds).exp();
        for z in &mut self.zones {
            z.elastic_deflection_m *= decay;
            if z.elastic_deflection_m < 1e-5 {
                z.elastic_deflection_m = 0.0;
            }
        }

        let air_torque = (vehicle_forward_speed_mps.abs() * 0.18).min(8.0);
        for p in &mut self.panels {
            if let PanelLatchState::Flapping {
                hinge_angle_rad,
                hinge_angular_vel,
            } = &mut p.latch_state
            {
                // Spring back toward semi-open rest angle + aerodynamic flutter.
                let target_angle = 0.22 + (air_torque * 0.06);
                let accel = (target_angle - *hinge_angle_rad) * 85.0 - *hinge_angular_vel * 5.5;
                *hinge_angular_vel += accel * dt_seconds;
                *hinge_angle_rad = (*hinge_angle_rad + *hinge_angular_vel * dt_seconds).clamp(0.0, 1.35);
            }
        }
    }

    fn deform_zone(&mut self, zone: CrushZone, allocated_energy_j: f32) -> f32 {
        let max_crush = self.config.max_crush_m.max(1e-4);
        let stiffness = self.config.crush_stiffness_j_per_m.max(1.0);
        let state = &mut self.zones[zone.index()];
        let headroom = (max_crush - state.plastic_dent_m).max(0.0);
        let raw_dent = allocated_energy_j / stiffness;
        let delta_dent = raw_dent.min(headroom);
        state.plastic_dent_m += delta_dent;
        state.normalized_crush = (state.plastic_dent_m / max_crush).clamp(0.0, 1.0);
        // Even once outer skin bottoms out at max_crush, structural frame absorbs the impact.
        state.absorbed_energy_j += allocated_energy_j;
        state.elastic_deflection_m = (state.elastic_deflection_m + delta_dent * 0.25).min(0.18);
        allocated_energy_j
    }

    fn update_mechanical_wear(&mut self) {
        let fl = self.zones[CrushZone::FrontLeft.index()].normalized_crush;
        let fc = self.zones[CrushZone::FrontCenter.index()].normalized_crush;
        let fr = self.zones[CrushZone::FrontRight.index()].normalized_crush;
        let rl = self.zones[CrushZone::RearLeft.index()].normalized_crush;
        let rc = self.zones[CrushZone::RearCenter.index()].normalized_crush;
        let rr = self.zones[CrushZone::RearRight.index()].normalized_crush;

        let new_rad = (1.0 - (0.85 * fc + 0.35 * (fl + fr) * 0.5)).clamp(0.0, 1.0);
        let new_front_axle = (1.0 - (0.75 * fl.max(fr) + 0.35 * fc)).clamp(0.0, 1.0);
        let new_rear_axle = (1.0 - (0.75 * rl.max(rr) + 0.35 * rc)).clamp(0.0, 1.0);

        self.radiator_integrity = self.radiator_integrity.min(new_rad);
        self.front_axle_integrity = self.front_axle_integrity.min(new_front_axle);
        self.rear_axle_integrity = self.rear_axle_integrity.min(new_rear_axle);
    }

    fn update_panel_latches(
        &mut self,
        hit_zone: CrushZone,
        plastic_energy_j: f32,
        impact_impulse_dir: Vec3,
    ) -> (Vec<CoachworkPanel>, Vec<CoachworkPanel>) {
        let mut newly_flapping = Vec::new();
        let mut newly_detached = Vec::new();
        let shear_scale = self.config.latch_shear_energy_j.max(1.0);
        let dir = impact_impulse_dir.normalize_or_zero();

        for panel_state in &mut self.panels {
            if matches!(panel_state.latch_state, PanelLatchState::Detached { .. }) {
                continue;
            }
            let panel = panel_state.panel;
            let mut hit_weight = 0.0_f32;
            let mut max_zone_crush = 0.0_f32;
            for &(coupled_zone, w) in panel.coupling_weights() {
                let z_crush = self.zones[coupled_zone.index()].normalized_crush;
                max_zone_crush = max_zone_crush.max(z_crush * w);
                if coupled_zone == hit_zone
                    || hit_zone.adjacent_zones().contains(&coupled_zone)
                {
                    let proximity = if coupled_zone == hit_zone { 1.0 } else { 0.45 };
                    hit_weight += w * proximity;
                }
            }
            if hit_weight <= 0.0 {
                continue;
            }

            let energy_loss = (plastic_energy_j / shear_scale) * hit_weight;
            let crush_floor = (1.0 - max_zone_crush * 1.15).clamp(0.0, 1.0);
            panel_state.latch_integrity =
                (panel_state.latch_integrity - energy_loss).min(crush_floor).clamp(0.0, 1.0);

            if panel_state.latch_integrity <= 0.0 {
                let eject_speed = (4.0 + (plastic_energy_j / 6_000.0).sqrt() * 2.5).min(24.0);
                let eject_dir = (panel.eject_direction() - dir * 0.45).normalize_or_zero();
                panel_state.latch_state = PanelLatchState::Detached {
                    eject_velocity: eject_dir * eject_speed,
                    eject_angular_vel: Vec3::new(3.5, 2.1, -4.0),
                };
                newly_detached.push(panel);
            } else if panel_state.latch_integrity <= self.config.flapping_threshold
                && matches!(panel_state.latch_state, PanelLatchState::Latched)
            {
                panel_state.latch_state = PanelLatchState::Flapping {
                    hinge_angle_rad: 0.28,
                    hinge_angular_vel: 3.2,
                };
                newly_flapping.push(panel);
            }
        }

        (newly_flapping, newly_detached)
    }
}

// ============================================================================
// 3. XPBD Cloth, Cape & Long-Range-Attachment (LRA) Solver
// ============================================================================

/// Single simulated vertex in an [`XpbdClothMesh`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct XpbdClothParticle {
    pub position: Vec3,
    pub prev_position: Vec3,
    pub predicted_position: Vec3,
    pub velocity: Vec3,
    /// Inverse mass (`1 / mass_kg`), or `0.0` if pinned / kinematically attached.
    pub inv_mass: f32,
}

impl XpbdClothParticle {
    /// Create a dynamic or pinned (`mass_kg <= 0.0`) cloth particle.
    #[must_use]
    pub fn new(position: Vec3, mass_kg: f32, pinned: bool) -> Self {
        let inv_mass = if pinned || mass_kg <= 0.0 {
            0.0
        } else {
            1.0 / mass_kg
        };
        Self {
            position,
            prev_position: position,
            predicted_position: position,
            velocity: Vec3::ZERO,
            inv_mass,
        }
    }

    /// True if this particle is pinned (`inv_mass == 0.0`).
    #[must_use]
    pub fn is_pinned(&self) -> bool {
        self.inv_mass <= 0.0
    }
}

/// XPBD edge distance constraint (`FXPBDSpringConstraints`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct XpbdDistanceConstraint {
    pub a: usize,
    pub b: usize,
    pub rest_length: f32,
    /// XPBD compliance (`1 / k`), `0.0` = infinitely stiff.
    pub compliance: f32,
}

/// XPBD 4-vertex dihedral bending constraint across shared edge `(p0, p1)` and wings `(p2, p3)`.
///
/// Mirrors UE 5.9 `FXPBDBendingConstraints`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct XpbdBendingConstraint {
    pub p0: usize,
    pub p1: usize,
    pub p2: usize,
    pub p3: usize,
    /// Rest dihedral angle in radians (`0.0` for flat sheet).
    pub rest_angle: f32,
    pub compliance: f32,
}

/// Kim et al. (2012) Long-Range Attachment (LRA) geodesic tether constraint.
///
/// Mirrors UE 5.9 `Chaos::Softs::FXPBDLongRangeConstraints`, bounding each dynamic particle's
/// Euclidean distance to its nearest geodesic pinned root so capes/banners never stretch like
/// rubber during high-G dives or dashes.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LraTetherConstraint {
    pub pinned_index: usize,
    pub dynamic_index: usize,
    /// Maximum allowed geodesic distance (`geodesic_rest_length * tether_scale`).
    pub max_distance: f32,
    pub compliance: f32,
}

/// Analytic body collider for soft-body cloth push-out (`FPBDSoftBodyCollisionConstraintBase`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum ClothBodyCollider {
    Sphere {
        center: Vec3,
        radius: f32,
        friction: f32,
    },
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f32,
        friction: f32,
    },
}

/// Quadratic aerodynamic wind & drag configuration (`FVelocityAndPressureField`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ClothAeroConfig {
    pub air_density: f32,
    pub drag_coeff: f32,
    pub lift_coeff: f32,
    pub turbulence_ratio: f32,
    pub damping: f32,
}

impl Default for ClothAeroConfig {
    fn default() -> Self {
        Self {
            air_density: 1.225,
            drag_coeff: 0.65,
            lift_coeff: 0.25,
            turbulence_ratio: 1.0,
            damping: 0.02,
        }
    }
}

/// Configuration for building a rectangular [`XpbdClothMesh`] cape/garment grid.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CapeGridConfig {
    pub cols: usize,
    pub rows: usize,
    pub spacing_m: f32,
    pub particle_mass_kg: f32,
    pub compliance_distance: f32,
    pub compliance_bending: f32,
    pub tether_scale: f32,
}

impl Default for CapeGridConfig {
    fn default() -> Self {
        Self {
            cols: 5,
            rows: 8,
            spacing_m: 0.25,
            particle_mass_kg: 0.1,
            compliance_distance: 1e-6,
            compliance_bending: 1e-3,
            tether_scale: 1.02,
        }
    }
}

/// Extended Position-Based Dynamics (`XPBD`) cloth & cape mesh solver.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct XpbdClothMesh {
    pub particles: Vec<XpbdClothParticle>,
    pub triangles: Vec<[usize; 3]>,
    pub distance_constraints: Vec<XpbdDistanceConstraint>,
    pub bending_constraints: Vec<XpbdBendingConstraint>,
    pub lra_tethers: Vec<LraTetherConstraint>,
    pub colliders: Vec<ClothBodyCollider>,
    pub aero: ClothAeroConfig,
    pub collision_thickness: f32,
    pub compliance_distance: f32,
    pub compliance_bending: f32,
    pub compliance_lra: f32,
}

impl XpbdClothMesh {
    /// Construct a planar rectangular cloth/cape grid (`cols x rows`) hanging from `origin` along
    /// `+X` width and `-Y` drop with `row == 0` pinned, complete with structural and shear distance
    /// constraints, interior dihedral bending constraints, and Dijkstra geodesic LRA tethers.
    #[must_use]
    pub fn new_cape_grid(origin: Vec3, config: CapeGridConfig) -> Self {
        let cols = config.cols.max(2);
        let rows = config.rows.max(2);
        let spacing_m = config.spacing_m;
        let particle_mass_kg = config.particle_mass_kg;
        let compliance_distance = config.compliance_distance;
        let compliance_bending = config.compliance_bending;
        let tether_scale = config.tether_scale;
        let mut particles = Vec::with_capacity(cols * rows);
        for r in 0..rows {
            for c in 0..cols {
                let pos = origin + Vec3::new(c as f32 * spacing_m, -(r as f32) * spacing_m, 0.0);
                particles.push(XpbdClothParticle::new(pos, particle_mass_kg, r == 0));
            }
        }

        let mut triangles = Vec::with_capacity((cols - 1) * (rows - 1) * 2);
        let mut distance_constraints = Vec::new();
        let mut bending_constraints = Vec::new();
        let mut edge_to_opposite: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();

        let idx = |r: usize, c: usize| r * cols + c;
        let mut add_dist = |a: usize, b: usize| {
            let rest = (particles[a].position - particles[b].position).length();
            distance_constraints.push(XpbdDistanceConstraint {
                a,
                b,
                rest_length: rest,
                compliance: compliance_distance,
            });
        };

        for r in 0..rows {
            for c in 0..cols {
                if c + 1 < cols {
                    add_dist(idx(r, c), idx(r, c + 1));
                }
                if r + 1 < rows {
                    add_dist(idx(r, c), idx(r + 1, c));
                }
                if r + 1 < rows && c + 1 < cols {
                    let i00 = idx(r, c);
                    let i10 = idx(r, c + 1);
                    let i01 = idx(r + 1, c);
                    let i11 = idx(r + 1, c + 1);
                    // Shear diagonals stabilize in-plane quad skew.
                    add_dist(i00, i11);
                    add_dist(i10, i01);

                    // Split quad into 2 consistently wound triangles: (i00, i01, i11) and (i00, i11, i10).
                    let t1 = [i00, i01, i11];
                    let t2 = [i00, i11, i10];
                    triangles.push(t1);
                    triangles.push(t2);

                    for tri in [t1, t2] {
                        for k in 0..3 {
                            let u = tri[k];
                            let v = tri[(k + 1) % 3];
                            let opp = tri[(k + 2) % 3];
                            let key = if u < v { (u, v) } else { (v, u) };
                            edge_to_opposite.entry(key).or_default().push(opp);
                        }
                    }
                }
            }
        }

        for ((p0, p1), opps) in edge_to_opposite {
            if opps.len() == 2 {
                let p2 = opps[0];
                let p3 = opps[1];
                let rest_angle = compute_dihedral_angle(
                    particles[p0].position,
                    particles[p1].position,
                    particles[p2].position,
                    particles[p3].position,
                );
                bending_constraints.push(XpbdBendingConstraint {
                    p0,
                    p1,
                    p2,
                    p3,
                    rest_angle,
                    compliance: compliance_bending,
                });
            }
        }

        let mut mesh = Self {
            particles,
            triangles,
            distance_constraints,
            bending_constraints,
            lra_tethers: Vec::new(),
            colliders: Vec::new(),
            aero: ClothAeroConfig::default(),
            collision_thickness: 0.015,
            compliance_distance,
            compliance_bending,
            compliance_lra: 0.0,
        };
        mesh.rebuild_geodesic_lra_tethers(tether_scale);
        mesh
    }

    /// Recompute Kim (2012) geodesic LRA tethers from every dynamic vertex to its closest
    /// geodesic pinned (`inv_mass == 0`) root across the distance constraint graph.
    pub fn rebuild_geodesic_lra_tethers(&mut self, tether_scale: f32) {
        let n = self.particles.len();
        let scale = tether_scale.clamp(0.5, 2.0);
        let mut adj = vec![Vec::new(); n];
        for c in &self.distance_constraints {
            adj[c.a].push((c.b, c.rest_length));
            adj[c.b].push((c.a, c.rest_length));
        }

        let mut dist = vec![f32::INFINITY; n];
        let mut root_pin = vec![None::<usize>; n];
        // Deterministic Dijkstra via BTreeSet keyed on ordered bit-pattern + index.
        let mut pq: BTreeSet<(u32, usize)> = BTreeSet::new();

        for (i, p) in self.particles.iter().enumerate() {
            if p.is_pinned() {
                dist[i] = 0.0;
                root_pin[i] = Some(i);
                pq.insert((0.0_f32.to_bits(), i));
            }
        }

        while let Some((d_bits, u)) = pq.pop_first() {
            let d = f32::from_bits(d_bits);
            if d > dist[u] {
                continue;
            }
            for &(v, w) in &adj[u] {
                let nd = d + w;
                if nd < dist[v] {
                    if dist[v].is_finite() {
                        pq.remove(&(dist[v].to_bits(), v));
                    }
                    dist[v] = nd;
                    root_pin[v] = root_pin[u];
                    pq.insert((nd.to_bits(), v));
                }
            }
        }

        self.lra_tethers.clear();
        for i in 0..n {
            if !self.particles[i].is_pinned()
                && let Some(pin) = root_pin[i]
                && dist[i].is_finite()
            {
                self.lra_tethers.push(LraTetherConstraint {
                    pinned_index: pin,
                    dynamic_index: i,
                    max_distance: dist[i] * scale,
                    compliance: self.compliance_lra,
                });
            }
        }
    }

    /// Move a pinned particle (`inv_mass == 0`) to a new animated world position (e.g., character
    /// shoulder sockets).
    pub fn set_pinned_position(&mut self, index: usize, position: Vec3) {
        if let Some(p) = self.particles.get_mut(index)
            && p.is_pinned()
        {
            p.position = position;
            p.prev_position = position;
            p.predicted_position = position;
            p.velocity = Vec3::ZERO;
        }
    }

    /// Step the cloth solver over `dt_seconds` using `substeps` XPBD sub-iterations.
    pub fn step(
        &mut self,
        dt_seconds: f32,
        substeps: u32,
        gravity: Vec3,
        wind_velocity: Vec3,
    ) {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() || self.particles.is_empty() {
            return;
        }
        let steps = substeps.max(1);
        let h = dt_seconds / (steps as f32);
        let inv_h = 1.0 / h;

        let mut lambda_dist = vec![0.0_f32; self.distance_constraints.len()];
        let mut lambda_bend = vec![0.0_f32; self.bending_constraints.len()];
        let mut lambda_lra = vec![0.0_f32; self.lra_tethers.len()];
        let mut aero_forces = vec![Vec3::ZERO; self.particles.len()];

        for _ in 0..steps {
            // 1. Accumulate triangle aerodynamic lift/drag forces.
            aero_forces.fill(Vec3::ZERO);
            self.accumulate_aero_forces(wind_velocity, &mut aero_forces);

            // 2. Predict positions via symplectic Euler.
            let damping_factor = (1.0 - self.aero.damping * h).clamp(0.0, 1.0);
            for (i, p) in self.particles.iter_mut().enumerate() {
                p.prev_position = p.position;
                if p.inv_mass > 0.0 {
                    let accel = gravity + aero_forces[i] * p.inv_mass;
                    p.velocity = (p.velocity + accel * h) * damping_factor;
                    p.predicted_position = p.position + p.velocity * h;
                } else {
                    p.predicted_position = p.position;
                }
            }

            // 3. Reset XPBD Lagrange multipliers for this substep.
            lambda_dist.fill(0.0);
            lambda_bend.fill(0.0);
            lambda_lra.fill(0.0);

            // 4. Solve Distance -> Bending -> LRA Tether -> Analytic Body Colliders.
            self.solve_distance_constraints(h, &mut lambda_dist);
            self.solve_bending_constraints(h, &mut lambda_bend);
            self.solve_lra_tethers(h, &mut lambda_lra);
            self.resolve_body_colliders();

            // 5. Derive velocities from XPBD position updates.
            for p in &mut self.particles {
                if p.inv_mass > 0.0 {
                    p.velocity = (p.predicted_position - p.prev_position) * inv_h;
                    p.position = p.predicted_position;
                }
            }
        }
    }

    fn accumulate_aero_forces(&self, wind_velocity: Vec3, out_forces: &mut [Vec3]) {
        let quarter_rho = 0.25 * self.aero.air_density.max(0.0);
        if quarter_rho <= 0.0 {
            return;
        }
        let cd = self.aero.drag_coeff.max(0.0);
        let cl = self.aero.lift_coeff.max(0.0);
        let tr = self.aero.turbulence_ratio.clamp(0.0, 1.0);

        for &[i0, i1, i2] in &self.triangles {
            let p0 = self.particles[i0].position;
            let p1 = self.particles[i1].position;
            let p2 = self.particles[i2].position;
            let n_raw = (p2 - p0).cross(p1 - p0);
            let double_area = n_raw.length();
            if double_area <= 1e-7 {
                continue;
            }
            let n = n_raw / double_area;

            let v_surf = (self.particles[i0].velocity
                + self.particles[i1].velocity
                + self.particles[i2].velocity)
                / 3.0;
            let v_rel = wind_velocity - v_surf;
            let v_sq = v_rel.length_squared();
            if v_sq <= 1e-9 {
                continue;
            }
            let v_dot_n = v_rel.dot(n);
            let turb = (1.0 - tr) / v_sq.sqrt() + tr;
            let tri_force = if v_dot_n >= 0.0 {
                quarter_rho * double_area * turb * ((cd - cl) * v_dot_n * v_rel + cl * v_sq * n)
            } else {
                quarter_rho * double_area * turb * ((cl - cd) * v_dot_n * v_rel - cl * v_sq * n)
            };
            let per_vert = tri_force / 3.0;
            out_forces[i0] += per_vert;
            out_forces[i1] += per_vert;
            out_forces[i2] += per_vert;
        }
    }

    fn solve_distance_constraints(&mut self, h: f32, lambdas: &mut [f32]) {
        let inv_h_sq = 1.0 / (h * h);
        for (idx, c) in self.distance_constraints.iter().enumerate() {
            let wa = self.particles[c.a].inv_mass;
            let wb = self.particles[c.b].inv_mass;
            let w_sum = wa + wb;
            if w_sum <= 0.0 {
                continue;
            }
            let delta =
                self.particles[c.a].predicted_position - self.particles[c.b].predicted_position;
            let len = delta.length();
            if len <= 1e-7 {
                continue;
            }
            let n = delta / len;
            let constraint_err = len - c.rest_length;
            let alpha = c.compliance.max(0.0) * inv_h_sq;
            let d_lambda = (-constraint_err - alpha * lambdas[idx]) / (w_sum + alpha);
            lambdas[idx] += d_lambda;

            if wa > 0.0 {
                self.particles[c.a].predicted_position += n * (wa * d_lambda);
            }
            if wb > 0.0 {
                self.particles[c.b].predicted_position -= n * (wb * d_lambda);
            }
        }
    }

    fn solve_bending_constraints(&mut self, h: f32, lambdas: &mut [f32]) {
        let inv_h_sq = 1.0 / (h * h);
        for (idx, c) in self.bending_constraints.iter().enumerate() {
            let p0 = self.particles[c.p0].predicted_position;
            let p1 = self.particles[c.p1].predicted_position;
            let p2 = self.particles[c.p2].predicted_position;
            let p3 = self.particles[c.p3].predicted_position;

            let w0 = self.particles[c.p0].inv_mass;
            let w1 = self.particles[c.p1].inv_mass;
            let w2 = self.particles[c.p2].inv_mass;
            let w3 = self.particles[c.p3].inv_mass;
            if w0 + w1 + w2 + w3 <= 0.0 {
                continue;
            }

            let e = p1 - p0;
            let e_len = e.length();
            if e_len <= 1e-6 {
                continue;
            }
            let e_hat = e / e_len;
            let a = p2 - p0;
            let b = p3 - p0;

            let c1 = e.cross(a);
            let c2 = b.cross(e);
            let len_c1 = c1.length();
            let len_c2 = c2.length();
            if len_c1 <= 1e-6 || len_c2 <= 1e-6 {
                continue;
            }
            let n1 = c1 / len_c1;
            let n2 = c2 / len_c2;

            let sin_phi = n2.cross(n1).dot(e_hat);
            let cos_phi = n1.dot(n2).clamp(-1.0, 1.0);
            let phi = sin_phi.atan2(cos_phi);
            let err = wrap_angle_pi_local(phi - c.rest_angle);

            // Bridson dihedral gradients ensuring zero net linear and angular momentum.
            let g2 = n1 * (e_len / len_c1);
            let g3 = n2 * (e_len / len_c2);
            let g1 = n1 * (-(a.dot(e_hat)) / len_c1) + n2 * (-(b.dot(e_hat)) / len_c2);
            let g0 = n1 * ((a - e).dot(e_hat) / len_c1) + n2 * ((b - e).dot(e_hat) / len_c2);

            let weighted_grad_sq = w0 * g0.length_squared()
                + w1 * g1.length_squared()
                + w2 * g2.length_squared()
                + w3 * g3.length_squared();
            let alpha = c.compliance.max(0.0) * inv_h_sq;
            let denom = weighted_grad_sq + alpha;
            if denom <= 1e-9 {
                continue;
            }

            let d_lambda = (-err - alpha * lambdas[idx]) / denom;
            lambdas[idx] += d_lambda;

            if w0 > 0.0 {
                self.particles[c.p0].predicted_position += g0 * (w0 * d_lambda);
            }
            if w1 > 0.0 {
                self.particles[c.p1].predicted_position += g1 * (w1 * d_lambda);
            }
            if w2 > 0.0 {
                self.particles[c.p2].predicted_position += g2 * (w2 * d_lambda);
            }
            if w3 > 0.0 {
                self.particles[c.p3].predicted_position += g3 * (w3 * d_lambda);
            }
        }
    }

    fn solve_lra_tethers(&mut self, h: f32, lambdas: &mut [f32]) {
        let inv_h_sq = 1.0 / (h * h);
        for (idx, t) in self.lra_tethers.iter().enumerate() {
            let w_dyn = self.particles[t.dynamic_index].inv_mass;
            if w_dyn <= 0.0 {
                continue;
            }
            let p_pin = self.particles[t.pinned_index].predicted_position;
            let p_dyn = self.particles[t.dynamic_index].predicted_position;
            let delta = p_dyn - p_pin;
            let dist = delta.length();
            if dist <= t.max_distance || dist <= 1e-7 {
                continue;
            }
            let n = delta / dist;
            let err = dist - t.max_distance;
            let alpha = t.compliance.max(0.0) * inv_h_sq;
            let d_lambda = (-err - alpha * lambdas[idx]) / (w_dyn + alpha);
            lambdas[idx] += d_lambda;
            self.particles[t.dynamic_index].predicted_position += n * (w_dyn * d_lambda);
        }
    }

    fn resolve_body_colliders(&mut self) {
        let thickness = self.collision_thickness.max(0.0);
        for p in &mut self.particles {
            if p.inv_mass <= 0.0 {
                continue;
            }
            for col in &self.colliders {
                let (closest, radius, friction) = match *col {
                    ClothBodyCollider::Sphere {
                        center,
                        radius,
                        friction,
                    } => (center, radius, friction),
                    ClothBodyCollider::Capsule {
                        a,
                        b,
                        radius,
                        friction,
                    } => {
                        let ab = b - a;
                        let len_sq = ab.length_squared();
                        let t = if len_sq > 1e-8 {
                            ((p.predicted_position - a).dot(ab) / len_sq).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        (a + ab * t, radius, friction)
                    }
                };
                let min_r = radius + thickness;
                let diff = p.predicted_position - closest;
                let dist = diff.length();
                if dist < min_r {
                    let normal = if dist > 1e-6 {
                        diff / dist
                    } else {
                        Vec3::Y
                    };
                    p.predicted_position = closest + normal * min_r;
                    // Coulomb tangential friction damping relative to prev_position.
                    let disp = p.predicted_position - p.prev_position;
                    let tang = disp - normal * disp.dot(normal);
                    let f = friction.clamp(0.0, 1.0);
                    p.predicted_position -= tang * f;
                }
            }
        }
    }
}

#[inline]
fn compute_dihedral_angle(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) -> f32 {
    let e = p1 - p0;
    let e_len = e.length();
    if e_len <= 1e-6 {
        return 0.0;
    }
    let e_hat = e / e_len;
    let n1 = e.cross(p2 - p0).normalize_or_zero();
    let n2 = (p3 - p0).cross(e).normalize_or_zero();
    if n1.length_squared() < 1e-6 || n2.length_squared() < 1e-6 {
        return 0.0;
    }
    n2.cross(n1).dot(e_hat).atan2(n1.dot(n2))
}

#[inline]
fn wrap_angle_pi_local(mut angle: f32) -> f32 {
    while angle > std::f32::consts::PI {
        angle -= std::f32::consts::TAU;
    }
    while angle < -std::f32::consts::PI {
        angle += std::f32::consts::TAU;
    }
    angle
}

// ============================================================================
// 4. Pendulum Web-Swing & Point-Launch Traversal (`spider-city`)
// ============================================================================

/// Active state of [`PendulumWebTether`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum WebTetherState {
    #[default]
    Detached,
    Swinging,
    Zipping,
}

/// Tuning specification for pendulum web-swinging and web-zip point launches.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct WebTetherConfig {
    pub gravity_mps2: f32,
    pub min_rope_len_m: f32,
    pub max_rope_len_m: f32,
    pub reel_speed_mps: f32,
    pub pump_accel_mps2: f32,
    pub steer_accel_mps2: f32,
    pub release_boost_gain: f32,
    pub release_loft_mps: f32,
    pub zip_speed_mps: f32,
    pub zip_arrival_radius_m: f32,
    pub substeps: u32,
}

impl Default for WebTetherConfig {
    fn default() -> Self {
        Self {
            gravity_mps2: 26.0,
            min_rope_len_m: 6.0,
            max_rope_len_m: 145.0,
            reel_speed_mps: 12.0,
            pump_accel_mps2: 27.0,
            steer_accel_mps2: 13.0,
            release_boost_gain: 1.10,
            release_loft_mps: 12.0,
            zip_speed_mps: 78.0,
            zip_arrival_radius_m: 2.6,
            substeps: 8,
        }
    }
}

/// Per-frame traversal inputs for [`PendulumWebTether`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct WebTetherInput {
    /// Forward swing pump input (`0.0..=1.0`).
    pub pump: f32,
    /// Rope reel control (`+1.0` = reel in, `-1.0` = reel out).
    pub reel: f32,
    /// Lateral/camera steer vector projected onto the swing tangent plane.
    pub steer_dir: Vec3,
    /// Camera aim direction used for release loft angle.
    pub aim_dir: Vec3,
}

/// Telemetry returned by [`PendulumWebTether::step`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct WebTetherStepResult {
    pub state: WebTetherState,
    pub distance_to_anchor: f32,
    pub is_taut: bool,
    pub centripetal_tension_accel: f32,
    pub arrived_at_zip_target: bool,
}

/// Unilateral pendulum web-swing & point-launch traversal solver (`spider-city/Player.js`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PendulumWebTether {
    pub state: WebTetherState,
    pub anchor: Vec3,
    pub rope_length: f32,
    pub tension_accel: f32,
    pub config: WebTetherConfig,
}

impl Default for PendulumWebTether {
    fn default() -> Self {
        Self::new(WebTetherConfig::default())
    }
}

impl PendulumWebTether {
    /// Construct a detached web tether with the supplied config.
    #[must_use]
    pub const fn new(config: WebTetherConfig) -> Self {
        Self {
            state: WebTetherState::Detached,
            anchor: Vec3::ZERO,
            rope_length: 0.0,
            tension_accel: 0.0,
            config,
        }
    }

    /// Attach the pendulum tether to a known world `anchor` point, initializing `rope_length` to
    /// the current distance clamped inside `[min_rope_len_m, max_rope_len_m]`.
    pub fn attach(&mut self, body_pos: Vec3, anchor: Vec3) {
        let dist = (anchor - body_pos).length();
        self.anchor = anchor;
        self.rope_length = dist.clamp(self.config.min_rope_len_m, self.config.max_rope_len_m);
        self.tension_accel = 0.0;
        self.state = WebTetherState::Swinging;
    }

    /// Raycast into `world` along `aim_dir` from `origin` and dynamically attach if geometry is hit.
    pub fn attach_with_raycast(
        &mut self,
        origin: Vec3,
        aim_dir: Vec3,
        world: &PhysicsWorldState,
    ) -> Option<Vec3> {
        let dir = aim_dir.normalize_or_zero();
        if dir.length_squared() <= 1e-6 {
            return None;
        }
        let to = origin + dir * self.config.max_rope_len_m;
        let hit = world.ray_cast_3d(origin, to, u32::MAX)?;
        if hit.distance < self.config.min_rope_len_m {
            return None;
        }
        self.attach(origin, hit.point);
        Some(hit.point)
    }

    /// Initiate a web-zip point-launch toward `perch_target`, returning the velocity impulse delta
    /// applied to launch the character cleanly toward the perch.
    pub fn point_launch_impulse(
        &mut self,
        body_pos: Vec3,
        perch_target: Vec3,
        current_vel: Vec3,
    ) -> Vec3 {
        let to = perch_target - body_pos;
        let dist = to.length();
        if dist <= 1e-5 {
            return Vec3::ZERO;
        }
        self.anchor = perch_target;
        self.rope_length = dist.clamp(self.config.min_rope_len_m, self.config.max_rope_len_m);
        self.state = WebTetherState::Zipping;
        let target_vel = (to / dist) * self.config.zip_speed_mps + Vec3::Y * 2.5;
        target_vel - current_vel
    }

    /// Release the active web tether, optionally applying `spider-city`'s bottom-of-arc boost
    /// and aim-pitch loft kick. Returns the post-release velocity.
    pub fn release(
        &mut self,
        body_pos: Vec3,
        velocity: &mut Vec3,
        aim_dir: Vec3,
        apply_boost: bool,
    ) -> Vec3 {
        if self.state == WebTetherState::Swinging && apply_boost {
            let rel = body_pos - self.anchor;
            let n = rel.normalize_or_zero();
            let bottom = ((-n.y - 0.25) / 0.75).clamp(0.0, 1.0);
            let gain = 1.0 + (self.config.release_boost_gain - 1.0) * (0.65 + 0.55 * bottom);
            *velocity *= gain;
            let up_aim = (aim_dir.normalize_or_zero().y * 1.6).clamp(0.0, 1.0);
            let rising_carry = (velocity.y / 20.0).clamp(0.0, 1.0);
            velocity.y += up_aim * self.config.release_loft_mps + rising_carry * 4.5;
        }
        self.state = WebTetherState::Detached;
        self.tension_accel = 0.0;
        *velocity
    }

    /// Advance pendulum or zip simulation over `dt_seconds`.
    ///
    /// When `state == Swinging`:
    /// - If `dist < rope_length`, the rope is **slack** and integrates ballistic freefall only.
    /// - If `dist >= rope_length`, projects position back onto `rope_length` and removes outward
    ///   radial velocity (`v_rad > 0`) without injecting artificial energy.
    pub fn step(
        &mut self,
        position: &mut Vec3,
        velocity: &mut Vec3,
        input: &WebTetherInput,
        dt_seconds: f32,
    ) -> WebTetherStepResult {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return WebTetherStepResult {
                state: self.state,
                distance_to_anchor: (*position - self.anchor).length(),
                is_taut: false,
                centripetal_tension_accel: self.tension_accel,
                arrived_at_zip_target: false,
            };
        }

        match self.state {
            WebTetherState::Detached => {
                velocity.y -= self.config.gravity_mps2 * dt_seconds;
                *position += *velocity * dt_seconds;
                WebTetherStepResult {
                    state: WebTetherState::Detached,
                    distance_to_anchor: 0.0,
                    is_taut: false,
                    centripetal_tension_accel: 0.0,
                    arrived_at_zip_target: false,
                }
            }
            WebTetherState::Zipping => {
                let to = self.anchor - *position;
                let dist = to.length();
                if dist <= self.config.zip_arrival_radius_m {
                    self.state = WebTetherState::Detached;
                    *velocity *= 0.25;
                    return WebTetherStepResult {
                        state: WebTetherState::Detached,
                        distance_to_anchor: dist,
                        is_taut: false,
                        centripetal_tension_accel: 0.0,
                        arrived_at_zip_target: true,
                    };
                }
                let dir = to / dist;
                *velocity = dir * self.config.zip_speed_mps;
                *position += *velocity * dt_seconds;
                WebTetherStepResult {
                    state: WebTetherState::Zipping,
                    distance_to_anchor: (*position - self.anchor).length(),
                    is_taut: true,
                    centripetal_tension_accel: 0.0,
                    arrived_at_zip_target: false,
                }
            }
            WebTetherState::Swinging => {
                let steps = self.config.substeps.max(1);
                let h = dt_seconds / (steps as f32);
                let mut is_taut = false;
                let mut tension = 0.0_f32;
                let g_vec = Vec3::new(0.0, -self.config.gravity_mps2, 0.0);

                // Reel rope length monotonically within [min_rope_len_m, max_rope_len_m].
                let reel = input.reel.clamp(-1.0, 1.0);
                if reel.abs() > 1e-4 {
                    self.rope_length = (self.rope_length - reel * self.config.reel_speed_mps * dt_seconds)
                        .clamp(self.config.min_rope_len_m, self.config.max_rope_len_m);
                }

                let pump = input.pump.clamp(0.0, 1.0);
                let steer = input.steer_dir.normalize_or_zero();

                for _ in 0..steps {
                    *velocity += g_vec * h;

                    let rel = *position - self.anchor;
                    let dist = rel.length();
                    if dist > 1e-5 {
                        let n = rel / dist;
                        if pump > 0.0 {
                            let tang = *velocity - n * velocity.dot(n);
                            if tang.length_squared() > 1e-5 {
                                *velocity += tang.normalize() * (pump * self.config.pump_accel_mps2 * h);
                            }
                        }
                        if steer.length_squared() > 1e-5 {
                            let steer_tang = steer - n * steer.dot(n);
                            if steer_tang.length_squared() > 1e-5 {
                                *velocity += steer_tang.normalize() * (self.config.steer_accel_mps2 * h);
                            }
                        }
                    }

                    *position += *velocity * h;

                    // Unilateral inextensible rope constraint: enforce only when dist >= rope_length.
                    let rel_post = *position - self.anchor;
                    let dist_post = rel_post.length();
                    if dist_post >= self.rope_length && dist_post > 1e-5 {
                        let n = rel_post / dist_post;
                        *position = self.anchor + n * self.rope_length;
                        let v_rad = velocity.dot(n);
                        if v_rad > 0.0 {
                            *velocity -= n * v_rad;
                        }
                        let v_tan_sq = (*velocity - n * velocity.dot(n)).length_squared();
                        tension = (g_vec.dot(n) + v_tan_sq / self.rope_length.max(0.1)).max(0.0);
                        is_taut = true;
                    } else {
                        is_taut = false;
                        tension = 0.0;
                    }
                }

                self.tension_accel = tension;
                WebTetherStepResult {
                    state: WebTetherState::Swinging,
                    distance_to_anchor: (*position - self.anchor).length(),
                    is_taut,
                    centripetal_tension_accel: tension,
                    arrived_at_zip_target: false,
                }
            }
        }
    }
}

// ============================================================================
// 5. Urban Storm-Drainage & Hydroplaning Runoff Grid (`raingame` + NASA Horne)
// ============================================================================

/// A storm-drain grate sink embedded in a street cell.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct StormGrateCell {
    /// Maximum drainage throughput (`m/s` vertical drawdown when clean).
    pub max_drain_rate_m_per_s: f32,
    /// Clog fraction (`0.0` = completely clear, `1.0` = completely blocked by storm debris).
    pub clog_factor: f32,
}

impl StormGrateCell {
    /// Effective drainage rate (`m/s`) accounting for debris clogging.
    #[must_use]
    pub fn effective_drain_rate(&self) -> f32 {
        self.max_drain_rate_m_per_s.max(0.0) * (1.0 - self.clog_factor.clamp(0.0, 1.0))
    }
}

/// Tire & surface parameters for NASA Horne dynamic hydroplaning evaluation.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct HydroplaneConfig {
    /// Tire inflation pressure in PSI (NASA Horne $V_p \approx 10.35\sqrt{p_{\text{psi}}}$ knots).
    pub tire_pressure_psi: f32,
    /// Tire tread groove depth in meters (e.g. `0.008` m = 8 mm).
    pub tread_depth_m: f32,
    /// Minimum water film depth (`m`) required to initiate hydrodynamic wedge build-up.
    pub min_film_threshold_m: f32,
    /// Baseline dry asphalt friction multiplier (`1.0`).
    pub dry_grip: f32,
    /// Lubricated wet asphalt grip before hydrodynamic liftoff (`e.g. 0.72`).
    pub wet_grip: f32,
    /// Residual traction when fully hydroplaning (`e.g. 0.08`).
    pub hydroplaning_floor_grip: f32,
}

impl Default for HydroplaneConfig {
    fn default() -> Self {
        Self {
            tire_pressure_psi: 32.0,
            tread_depth_m: 0.008,
            min_film_threshold_m: 0.0015,
            dry_grip: 1.0,
            wet_grip: 0.72,
            hydroplaning_floor_grip: 0.08,
        }
    }
}

/// Per-wheel hydroplaning & traction loss telemetry returned by [`StormDrainageGrid`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TireHydroplaneState {
    /// Sampled water film thickness `h(x, z)` under the tire patch (`m`).
    pub water_film_depth_m: f32,
    /// NASA Horne critical dynamic hydroplaning speed (`m/s`).
    pub horne_critical_speed_mps: f32,
    /// Normalized hydroplaning severity (`0.0` = full contact, `1.0` = full dynamic liftoff).
    pub hydroplane_factor: f32,
    /// Combined tire traction multiplier (`0.08..=1.0`).
    pub traction_multiplier: f32,
    /// True once hydrodynamic liftoff exceeds `0.5`.
    pub is_hydroplaning: bool,
}

/// 2D shallow-water street-crown runoff & cloggable storm-grate simulation grid.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct StormDrainageGrid {
    pub width: usize,
    pub height: usize,
    pub cell_size_m: f32,
    pub origin_x: f32,
    pub origin_z: f32,
    pub runoff_rate: f32,
    pub evaporation_m_per_s: f32,
    elevation_m: Vec<f32>,
    water_depth_m: Vec<f32>,
    grates: Vec<Option<StormGrateCell>>,
    pub total_rainfall_volume_m3: f32,
    pub total_drained_volume_m3: f32,
}

impl StormDrainageGrid {
    /// Construct a flat drainage grid of size `width x height`.
    #[must_use]
    pub fn new(width: usize, height: usize, cell_size_m: f32, origin_x: f32, origin_z: f32) -> Self {
        let width = width.max(2);
        let height = height.max(2);
        let len = width * height;
        Self {
            width,
            height,
            cell_size_m: cell_size_m.max(0.1),
            origin_x,
            origin_z,
            runoff_rate: 1.8,
            evaporation_m_per_s: 0.0,
            elevation_m: vec![0.0; len],
            water_depth_m: vec![0.0; len],
            grates: vec![None; len],
            total_rainfall_volume_m3: 0.0,
            total_drained_volume_m3: 0.0,
        }
    }

    /// Construct a crowned urban street running along `+Z` with a raised center crown, sunken
    /// curb gutters along the outer `x` edges, and raised curbs beyond the gutters.
    #[must_use]
    pub fn new_crowned_street(
        width: usize,
        height: usize,
        cell_size_m: f32,
        crown_height_m: f32,
        gutter_depth_m: f32,
    ) -> Self {
        let mut grid = Self::new(
            width,
            height,
            cell_size_m,
            -((width as f32) * cell_size_m) * 0.5,
            -((height as f32) * cell_size_m) * 0.5,
        );
        let half_w = ((grid.width - 1) as f32) * 0.5;
        for iz in 0..grid.height {
            for ix in 0..grid.width {
                let norm_x = if half_w > 0.0 {
                    ((ix as f32) - half_w).abs() / half_w
                } else {
                    0.0
                };
                // Center crown slopes laterally down into curb gutters near norm_x ~ 0.8,
                // then steps up onto the raised sidewalk lip at the outer perimeter.
                let elev = if norm_x >= 0.92 {
                    crown_height_m + 0.12
                } else if norm_x >= 0.72 {
                    -gutter_depth_m
                } else {
                    let t = (norm_x / 0.72).clamp(0.0, 1.0);
                    crown_height_m * (1.0 - t.powf(1.62))
                };
                let idx = iz * grid.width + ix;
                grid.elevation_m[idx] = elev;
            }
        }
        grid
    }

    /// Set terrain elevation (`m`) at grid coordinates `(ix, iz)`.
    pub fn set_elevation(&mut self, ix: usize, iz: usize, elevation_m: f32) {
        if ix < self.width && iz < self.height && elevation_m.is_finite() {
            self.elevation_m[iz * self.width + ix] = elevation_m;
        }
    }

    /// Install or update a storm grate sink at `(ix, iz)`.
    pub fn set_grate(&mut self, ix: usize, iz: usize, max_drain_rate_m_per_s: f32, clog_factor: f32) {
        if ix < self.width && iz < self.height {
            self.grates[iz * self.width + ix] = Some(StormGrateCell {
                max_drain_rate_m_per_s: max_drain_rate_m_per_s.max(0.0),
                clog_factor: clog_factor.clamp(0.0, 1.0),
            });
        }
    }

    /// Update clogging factor (`0.0..=1.0`) of an existing storm grate.
    pub fn set_grate_clog(&mut self, ix: usize, iz: usize, clog_factor: f32) -> bool {
        if ix < self.width && iz < self.height
            && let Some(grate) = &mut self.grates[iz * self.width + ix]
        {
            grate.clog_factor = clog_factor.clamp(0.0, 1.0);
            return true;
        }
        false
    }

    /// Read water film depth `h` (`m`) at cell `(ix, iz)`.
    #[must_use]
    pub fn cell_water_depth(&self, ix: usize, iz: usize) -> f32 {
        if ix < self.width && iz < self.height {
            self.water_depth_m[iz * self.width + ix]
        } else {
            0.0
        }
    }

    /// Advance rainfall accumulation, CFL-safe overland runoff, and storm-grate sinks.
    pub fn step(&mut self, rainfall_rate_m_per_s: f32, dt_seconds: f32) {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return;
        }
        let cell_area = self.cell_size_m * self.cell_size_m;
        let rain_add = rainfall_rate_m_per_s.max(0.0) * dt_seconds;
        if rain_add > 0.0 {
            for h in &mut self.water_depth_m {
                *h += rain_add;
            }
            self.total_rainfall_volume_m3 += rain_add * cell_area * (self.water_depth_m.len() as f32);
        }

        // Shallow-water overland flux along negative hydraulic head gradients.
        let n = self.width * self.height;
        let mut net_delta = vec![0.0_f32; n];
        let flow_k = (self.runoff_rate * dt_seconds / self.cell_size_m).clamp(0.0, 0.24);

        for iz in 0..self.height {
            for ix in 0..self.width {
                let idx = iz * self.width + ix;
                let h_self = self.water_depth_m[idx];
                if h_self <= 1e-7 {
                    continue;
                }
                let head_self = self.elevation_m[idx] + h_self;
                let mut diffs = [0.0_f32; 4];
                let mut neighbors = [usize::MAX; 4];
                let mut total_diff = 0.0_f32;

                let candidates = [
                    (ix > 0).then(|| idx - 1),
                    (ix + 1 < self.width).then(|| idx + 1),
                    (iz > 0).then(|| idx - self.width),
                    (iz + 1 < self.height).then(|| idx + self.width),
                ];

                for (slot, cand) in candidates.into_iter().enumerate() {
                    if let Some(nidx) = cand {
                        let head_n = self.elevation_m[nidx] + self.water_depth_m[nidx];
                        let dh = (head_self - head_n).min(h_self);
                        if dh > 0.0 {
                            diffs[slot] = dh;
                            neighbors[slot] = nidx;
                            total_diff += dh;
                        }
                    }
                }

                if total_diff > 1e-7 {
                    // Clamp outflow to available water depth to guarantee strict positivity & mass balance.
                    let max_out = h_self * 0.95;
                    let raw_out = (total_diff * flow_k).min(max_out);
                    for slot in 0..4 {
                        let nidx = neighbors[slot];
                        if nidx != usize::MAX && diffs[slot] > 0.0 {
                            let flux = raw_out * (diffs[slot] / total_diff);
                            net_delta[idx] -= flux;
                            net_delta[nidx] += flux;
                        }
                    }
                }
            }
        }

        for (h, d) in self.water_depth_m.iter_mut().zip(net_delta) {
            *h = (*h + d).max(0.0);
        }

        // Apply storm-grate sinks and optional ambient evaporation.
        let evap = self.evaporation_m_per_s.max(0.0) * dt_seconds;
        for (idx, h) in self.water_depth_m.iter_mut().enumerate() {
            if let Some(grate) = &self.grates[idx] {
                let cap = grate.effective_drain_rate() * dt_seconds;
                let drained = h.min(cap);
                *h -= drained;
                self.total_drained_volume_m3 += drained * cell_area;
            }
            if evap > 0.0 {
                *h = (*h - evap).max(0.0);
            }
        }
    }

    /// Bilinearly sample standing water film thickness `h(x, z)` at world coordinates `(x, z)`.
    #[must_use]
    pub fn sample_film_depth(&self, world_x: f32, world_z: f32) -> f32 {
        let fx = ((world_x - self.origin_x) / self.cell_size_m - 0.5)
            .clamp(0.0, (self.width - 1) as f32);
        let fz = ((world_z - self.origin_z) / self.cell_size_m - 0.5)
            .clamp(0.0, (self.height - 1) as f32);
        let ix0 = (fx.floor() as usize).min(self.width - 1);
        let iz0 = (fz.floor() as usize).min(self.height - 1);
        let ix1 = (ix0 + 1).min(self.width - 1);
        let iz1 = (iz0 + 1).min(self.height - 1);
        let tx = fx - (ix0 as f32);
        let tz = fz - (iz0 as f32);

        let h00 = self.water_depth_m[iz0 * self.width + ix0];
        let h10 = self.water_depth_m[iz0 * self.width + ix1];
        let h01 = self.water_depth_m[iz1 * self.width + ix0];
        let h11 = self.water_depth_m[iz1 * self.width + ix1];

        let h0 = h00 + (h10 - h00) * tx;
        let h1 = h01 + (h11 - h01) * tx;
        h0 + (h1 - h0) * tz
    }

    /// Compute tire hydroplaning traction loss at `(world_x, world_z)` and `tire_speed_mps` using
    /// the NASA Horne critical speed equation $V_p \approx 10.35\sqrt{p_{\text{psi}}}$ knots
    /// ($\approx 5.324\sqrt{p_{\text{psi}}}$ m/s; wait—10.35 knots = 5.324 m/s, while NASA TN D-2056
    /// rolling vs locked wheel uses $10.35\sqrt{p}$ knots = $5.32\sqrt{p}$ m/s, or $9\sqrt{p}$ knots
    /// = $4.63\sqrt{p}$ m/s for spin-down onset).
    #[must_use]
    pub fn evaluate_tire_hydroplane(
        &self,
        world_x: f32,
        world_z: f32,
        tire_speed_mps: f32,
        config: &HydroplaneConfig,
    ) -> TireHydroplaneState {
        let film = self.sample_film_depth(world_x, world_z);
        let psi = config.tire_pressure_psi.max(5.0);
        // NASA Horne dynamic hydroplaning onset: 9.0 * sqrt(p_psi) knots ~= 4.63 * sqrt(p_psi) m/s.
        let horne_critical_speed_mps = 4.63 * psi.sqrt();

        let film_span = (config.tread_depth_m - config.min_film_threshold_m).max(1e-4);
        let film_severity = ((film - config.min_film_threshold_m) / film_span).clamp(0.0, 1.0);
        let speed_ratio =
            (tire_speed_mps.abs() / horne_critical_speed_mps.max(0.1)).clamp(0.0, 1.5);
        // Hydrodynamic wedge lift scales quadratically with speed ratio above 0.65 * Vp.
        let speed_lift = ((speed_ratio - 0.65) / 0.35).clamp(0.0, 1.0).powi(2);

        let hydroplane_factor = (film_severity * speed_lift).clamp(0.0, 1.0);
        let wetness = (film / config.min_film_threshold_m.max(1e-4)).clamp(0.0, 1.0);
        let lubricated_grip = config.dry_grip + (config.wet_grip - config.dry_grip) * wetness;
        let traction_multiplier = lubricated_grip
            + (config.hydroplaning_floor_grip - lubricated_grip) * hydroplane_factor;

        TireHydroplaneState {
            water_film_depth_m: film,
            horne_critical_speed_mps,
            hydroplane_factor,
            traction_multiplier: traction_multiplier.clamp(0.0, 1.0),
            is_hydroplaning: hydroplane_factor >= 0.5,
        }
    }
}

// ============================================================================
// Unit Tests (>= 15 Verification Gates)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn build_anchored_pillar_graph() -> StrainDestructionGraph {
        let mut g = StrainDestructionGraph::new();
        // Base anchored chunk (id 1), plus 3 stacked upper chunks (ids 2, 3, 4).
        g.add_chunk(FractureChunkNode::new(
            1,
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::splat(0.5),
            500.0,
            true,
        ));
        g.add_chunk(FractureChunkNode::new(
            2,
            Vec3::new(0.0, 1.5, 0.0),
            Vec3::splat(0.5),
            400.0,
            false,
        ));
        g.add_chunk(FractureChunkNode::new(
            3,
            Vec3::new(0.0, 2.5, 0.0),
            Vec3::splat(0.5),
            350.0,
            false,
        ));
        g.add_chunk(FractureChunkNode::new(
            4,
            Vec3::new(0.0, 3.5, 0.0),
            Vec3::splat(0.5),
            300.0,
            false,
        ));

        assert!(g.add_bond(StrainBond::new(1, 2, 120.0, 1.0)));
        assert!(g.add_bond(StrainBond::new(2, 3, 220.0, 1.0)));
        assert!(g.add_bond(StrainBond::new(3, 4, 220.0, 1.0)));
        g
    }

    #[test]
    fn destruction_sub_threshold_impact_keeps_pillar_anchored() {
        let mut g = build_anchored_pillar_graph();
        let total = g.total_mass();
        let receipt = g.apply_impact_impulse(Vec3::new(0.0, 1.0, 0.0), Vec3::new(50.0, 0.0, 0.0), 1.5);
        assert_eq!(receipt.bonds_severed, 0);
        assert_eq!(receipt.active_island_count, 0);
        assert_eq!(receipt.anchored_chunk_count, 4);
        assert!((g.anchored_mass() - total).abs() < 1e-4);
    }

    #[test]
    fn destruction_severs_base_releases_coherent_upper_island_and_shatters_further() {
        let mut g = build_anchored_pillar_graph();
        let total_mass = g.total_mass();
        assert!((total_mass - 1_550.0).abs() < 1e-4);

        // Hit right on base bond (1-2 at y=1.0) with tight radius so upper bonds (2-3, 3-4) stay intact.
        let r1 = g.apply_impact_impulse(Vec3::new(0.0, 1.0, 0.0), Vec3::new(180.0, 0.0, 0.0), 0.75);
        assert_eq!(r1.bonds_severed, 1);
        assert_eq!(r1.anchored_chunk_count, 1);
        assert_eq!(r1.active_island_count, 1);
        assert_eq!(r1.newly_released_island_ids.len(), 1);

        let upper = &g.released_islands()[0];
        assert_eq!(upper.chunk_ids, vec![2, 3, 4]);
        assert!((upper.mass_kg - 1_050.0).abs() < 1e-3);
        assert!(upper.linear_velocity.x > 0.0);
        assert!((g.anchored_mass() + upper.mass_kg - total_mass).abs() < 1e-3);

        // Second higher impulse hits between chunk 2 and chunk 3 (y=2.0), shattering the released island.
        let r2 = g.apply_impact_impulse(Vec3::new(0.0, 2.0, 0.0), Vec3::new(400.0, 50.0, 0.0), 0.6);
        assert!(r2.bonds_severed >= 1);
        assert_eq!(g.released_islands().len(), 2);

        let island_mass_sum: f32 = g.released_islands().iter().map(|i| i.mass_kg).sum();
        assert!(
            (g.anchored_mass() + island_mass_sum - total_mass).abs() < 1e-3,
            "mass must be conserved after shattering"
        );
    }

    #[test]
    fn destruction_island_step_advances_chunks_and_conserves_mass() {
        let mut g = build_anchored_pillar_graph();
        g.apply_impact_impulse(Vec3::new(0.0, 1.0, 0.0), Vec3::new(200.0, 0.0, 0.0), 0.75);
        let y_before = g.chunk(4).expect("chunk 4 exists").position.y;
        g.step_islands(0.5, Vec3::new(0.0, -9.81, 0.0));
        let y_after = g.chunk(4).expect("chunk 4 exists").position.y;
        assert!(y_after < y_before, "released island chunk positions must fall under gravity");
        assert!(g.chunk(1).expect("chunk 1 anchored").position.y == 0.5);
    }

    #[test]
    fn coachwork_sub_yield_elastic_hit_leaves_zero_plastic_dent() {
        let mut rig = CoachworkCrushRig::default();
        let out = rig.apply_impact(CrushZone::FrontCenter, 1_800.0, Vec3::Z);
        assert!(!out.exceeded_elastic_yield);
        assert_eq!(out.plastic_dent_delta_m, 0.0);
        assert_eq!(rig.zone(CrushZone::FrontCenter).plastic_dent_m, 0.0);
        assert!(rig.zone(CrushZone::FrontCenter).elastic_deflection_m > 0.0);

        // After rebound steps, transient elastic compression decays back to 0.
        for _ in 0..120 {
            rig.step(1.0 / 60.0, 0.0);
        }
        assert_eq!(rig.zone(CrushZone::FrontCenter).elastic_deflection_m, 0.0);
        assert_eq!(rig.radiator_integrity, 1.0);
    }

    #[test]
    fn coachwork_high_energy_frontal_crash_spills_absorbs_energy_and_detaches_panels() {
        let mut rig = CoachworkCrushRig::default();

        // First moderate frontal crash dents FrontCenter, spills to FrontLeft/FrontRight, and starts flapping.
        let hit1 = rig.apply_impact(CrushZone::FrontCenter, 26_000.0, Vec3::Z);
        assert!(hit1.exceeded_elastic_yield);
        assert!(hit1.plastic_dent_delta_m > 0.0);
        assert!(rig.zone(CrushZone::FrontLeft).plastic_dent_m > 0.0);
        assert!(rig.zone(CrushZone::FrontRight).plastic_dent_m > 0.0);
        assert!(rig.zone(CrushZone::RearCenter).plastic_dent_m == 0.0);
        let absorbed_1 = rig.total_absorbed_energy_j;
        assert!(absorbed_1 > 0.0);
        assert!(matches!(
            rig.panel(CoachworkPanel::Hood).latch_state,
            PanelLatchState::Flapping { .. } | PanelLatchState::Detached { .. }
        ));

        // Second severe frontal crash absorbs monotonically more energy and detaches BumperFront & Hood.
        let hit2 = rig.apply_impact(CrushZone::FrontCenter, 65_000.0, Vec3::Z);
        assert!(rig.total_absorbed_energy_j > absorbed_1);
        assert!(hit2.kinetic_energy_absorbed_j > hit1.kinetic_energy_absorbed_j);
        assert!(matches!(
            rig.panel(CoachworkPanel::BumperFront).latch_state,
            PanelLatchState::Detached { .. }
        ));
        assert!(matches!(
            rig.panel(CoachworkPanel::Hood).latch_state,
            PanelLatchState::Detached { .. }
        ));
        assert!(rig.radiator_integrity < 0.5);
        assert!(rig.front_axle_integrity < 0.7);
    }

    #[test]
    fn coachwork_repair_restores_all_zones_and_latches() {
        let mut rig = CoachworkCrushRig::default();
        rig.apply_impact(CrushZone::SideLeft, 60_000.0, Vec3::X);
        assert!(rig.zone(CrushZone::SideLeft).plastic_dent_m > 0.0);
        rig.repair();
        assert_eq!(rig.zone(CrushZone::SideLeft).plastic_dent_m, 0.0);
        assert_eq!(rig.total_absorbed_energy_j, 0.0);
        assert!(matches!(
            rig.panel(CoachworkPanel::DoorLeft).latch_state,
            PanelLatchState::Latched
        ));
    }

    #[test]
    fn xpbd_cloth_pinned_cape_with_lra_does_not_overstretch_under_high_g() {
        let mut cloth = XpbdClothMesh::new_cape_grid(
            Vec3::new(0.0, 2.0, 0.0),
            CapeGridConfig {
                cols: 5,
                rows: 8,
                spacing_m: 0.25,
                particle_mass_kg: 0.1,
                compliance_distance: 1e-6,
                compliance_bending: 1e-3,
                tether_scale: 1.02,
            },
        );
        let rest_drop = 7.0 * 0.25; // 1.75m total length from top pin to bottom hem.

        // Simulate intense 50 m/s^2 downward orbital dive acceleration.
        for _ in 0..90 {
            cloth.step(1.0 / 60.0, 6, Vec3::new(0.0, -50.0, 0.0), Vec3::ZERO);
        }

        // Top row stays pinned at y = 2.0; bottom hem stays bounded by geodesic LRA tether.
        let top_left = cloth.particles[0].position;
        assert!((top_left.y - 2.0).abs() < 1e-6);

        let bottom_center = cloth.particles[7 * 5 + 2].position;
        let actual_drop = top_left.y - bottom_center.y;
        assert!(
            actual_drop <= rest_drop * 1.05,
            "LRA tether should prevent rubber stretching: drop={actual_drop}, rest={rest_drop}"
        );
    }

    #[test]
    fn xpbd_cloth_deflects_outside_body_capsule_collider() {
        let mut cloth = XpbdClothMesh::new_cape_grid(
            Vec3::new(-0.5, 2.0, 0.0),
            CapeGridConfig {
                cols: 5,
                rows: 6,
                spacing_m: 0.25,
                particle_mass_kg: 0.1,
                compliance_distance: 1e-5,
                compliance_bending: 1e-3,
                tether_scale: 1.03,
            },
        );
        let cap_a = Vec3::new(0.0, 0.8, 0.15);
        let cap_b = Vec3::new(0.0, 1.8, 0.15);
        let cap_r = 0.25;
        cloth.colliders.push(ClothBodyCollider::Capsule {
            a: cap_a,
            b: cap_b,
            radius: cap_r,
            friction: 0.4,
        });

        // Blow wind toward +Z directly into the character capsule.
        for _ in 0..60 {
            cloth.step(
                1.0 / 60.0,
                6,
                Vec3::new(0.0, -9.81, 0.0),
                Vec3::new(0.0, 0.0, 12.0),
            );
        }

        for p in &cloth.particles {
            if !p.is_pinned() {
                let d = point_to_segment_distance(p.position, cap_a, cap_b);
                assert!(
                    d >= cap_r - 1e-4,
                    "cloth particle penetrated capsule collider: d={d} < {cap_r}"
                );
            }
        }
    }

    #[test]
    fn xpbd_cloth_aerodynamic_wind_billows_cape_downwind() {
        let mut cloth = XpbdClothMesh::new_cape_grid(
            Vec3::new(-0.4, 2.0, 0.0),
            CapeGridConfig {
                cols: 4,
                rows: 6,
                spacing_m: 0.25,
                particle_mass_kg: 0.08,
                compliance_distance: 1e-5,
                compliance_bending: 2e-3,
                tether_scale: 1.03,
            },
        );
        for _ in 0..60 {
            cloth.step(
                1.0 / 60.0,
                4,
                Vec3::new(0.0, -9.81, 0.0),
                Vec3::new(0.0, 0.0, 15.0),
            );
        }
        let hem = cloth.particles[5 * 4 + 2].position;
        assert!(hem.z > 0.4, "wind along +Z should billow cape hem downwind, z={}", hem.z);
    }

    #[test]
    fn pendulum_web_conserves_mechanical_energy_and_bounds_radius() {
        let mut tether = PendulumWebTether::new(WebTetherConfig {
            gravity_mps2: 9.81,
            substeps: 16,
            ..WebTetherConfig::default()
        });
        let anchor = Vec3::new(0.0, 30.0, 0.0);
        let mut pos = Vec3::new(20.0, 30.0, 0.0); // Horizontal release at L = 20m.
        let mut vel = Vec3::ZERO;
        tether.attach(pos, anchor);
        assert!((tether.rope_length - 20.0).abs() < 1e-4);

        let e0 = 0.5 * vel.length_squared() + tether.config.gravity_mps2 * pos.y;
        let input = WebTetherInput::default();
        let mut max_dist = 0.0_f32;
        for _ in 0..180 {
            let res = tether.step(&mut pos, &mut vel, &input, 1.0 / 60.0);
            max_dist = max_dist.max(res.distance_to_anchor);
            let e = 0.5 * vel.length_squared() + tether.config.gravity_mps2 * pos.y;
            assert!(
                e <= e0 + 0.35,
                "passive pendulum must not gain explosive energy: e={e}, e0={e0}"
            );
        }
        assert!(max_dist <= tether.rope_length + 1e-3);
    }

    #[test]
    fn pendulum_web_allows_slack_freefall_inside_rope_radius() {
        let mut tether = PendulumWebTether::default();
        let anchor = Vec3::new(0.0, 30.0, 0.0);
        let mut pos = Vec3::new(0.0, 10.0, 0.0);
        let mut vel = Vec3::new(0.0, 8.0, 0.0); // Moving upward toward anchor -> slack!
        tether.attach(pos, anchor);

        let res = tether.step(&mut pos, &mut vel, &WebTetherInput::default(), 1.0 / 60.0);
        assert!(!res.is_taut);
        assert_eq!(res.centripetal_tension_accel, 0.0);
        assert!(res.distance_to_anchor < tether.rope_length);
    }

    #[test]
    fn pendulum_web_raycast_attach_zip_and_release_loft() {
        let mut world = PhysicsWorldState::new();
        world.add_static_aabb(Vec3::new(15.0, 20.0, -2.0), Vec3::new(20.0, 40.0, 2.0));

        let mut tether = PendulumWebTether::default();
        let origin = Vec3::new(0.0, 10.0, 0.0);
        let aim = Vec3::new(15.0, 18.0, 0.0).normalize();
        let hit = tether.attach_with_raycast(origin, aim, &world);
        assert!(hit.is_some());
        assert_eq!(tether.state, WebTetherState::Swinging);

        let mut pos = origin;
        let mut vel = Vec3::new(18.0, 0.0, 0.0);
        let post_release = tether.release(pos, &mut vel, Vec3::new(1.0, 0.6, 0.0), true);
        assert_eq!(tether.state, WebTetherState::Detached);
        assert!(post_release.y > 4.0);

        let perch = Vec3::new(15.0, 25.0, 0.0);
        let zip_impulse = tether.point_launch_impulse(pos, perch, vel);
        assert_eq!(tether.state, WebTetherState::Zipping);
        assert!(zip_impulse.length() > 10.0);
        vel += zip_impulse;
        for _ in 0..30 {
            let res = tether.step(&mut pos, &mut vel, &WebTetherInput::default(), 1.0 / 60.0);
            if res.arrived_at_zip_target {
                break;
            }
        }
        assert_eq!(tether.state, WebTetherState::Detached);
    }

    #[test]
    fn storm_drainage_clean_grates_keep_gutter_clear_while_clogged_grates_pool_and_hydroplane() {
        // Build two identical crowned streets: one with open storm grates, one with clogged grates.
        let mut clean = StormDrainageGrid::new_crowned_street(16, 16, 1.0, 0.12, 0.06);
        let mut clogged = clean.clone();

        for iz in [4, 11] {
            for ix in [1, 14] {
                clean.set_grate(ix, iz, 0.05, 0.0);
                clogged.set_grate(ix, iz, 0.05, 0.96);
            }
        }

        // Heavy tropical downpour for 6 seconds.
        for _ in 0..120 {
            clean.step(0.002, 0.05);
            clogged.step(0.002, 0.05);
        }

        // Gutter coordinates near ix=1 (world_x = -6.5, world_z = -3.5 -> near grate (1, 4)).
        let gx = clean.origin_x + 1.5 * clean.cell_size_m;
        let gz = clean.origin_z + 4.5 * clean.cell_size_m;
        let clean_depth = clean.sample_film_depth(gx, gz);
        let clogged_depth = clogged.sample_film_depth(gx, gz);

        assert!(
            clogged_depth > clean_depth * 3.0 && clogged_depth > 0.004,
            "clogged grate should pool gutter water: clean={clean_depth}, clogged={clogged_depth}"
        );
        assert!(clean.total_drained_volume_m3 > clogged.total_drained_volume_m3);

        let cfg = HydroplaneConfig::default();
        let slow = clogged.evaluate_tire_hydroplane(gx, gz, 8.0, &cfg);
        let fast = clogged.evaluate_tire_hydroplane(gx, gz, 30.0, &cfg);
        assert!(!slow.is_hydroplaning);
        assert!(fast.is_hydroplaning);
        assert!(fast.traction_multiplier < slow.traction_multiplier * 0.5);
    }

    #[test]
    fn storm_drainage_conserves_water_volume_with_closed_grates() {
        let mut grid = StormDrainageGrid::new_crowned_street(10, 10, 1.0, 0.10, 0.05);
        for _ in 0..40 {
            grid.step(0.001, 0.05);
        }
        let cell_area = grid.cell_size_m * grid.cell_size_m;
        let stored_volume: f32 = grid.water_depth_m.iter().map(|&h| h * cell_area).sum();
        assert!(
            (stored_volume - grid.total_rainfall_volume_m3).abs() < 1e-4,
            "closed street water volume must match cumulative rainfall"
        );
    }

    #[test]
    fn xpbd_dihedral_bending_restores_folded_sheet_toward_flat_rest() {
        let mut cloth = XpbdClothMesh::new_cape_grid(
            Vec3::new(0.0, 2.0, 0.0),
            CapeGridConfig {
                cols: 3,
                rows: 2,
                spacing_m: 0.5,
                particle_mass_kg: 0.1,
                compliance_distance: 1e-6,
                compliance_bending: 1e-5,
                tether_scale: 1.2,
            },
        );
        // Fold bottom row upward in Z out of plane while top row remains pinned.
        for c in 0..3 {
            cloth.particles[3 + c].position.z += 0.35;
            cloth.particles[3 + c].prev_position = cloth.particles[3 + c].position;
        }
        let z_before = cloth.particles[4].position.z;
        for _ in 0..45 {
            cloth.step(1.0 / 60.0, 6, Vec3::ZERO, Vec3::ZERO);
        }
        let z_after = cloth.particles[4].position.z;
        assert!(
            z_after.abs() < z_before.abs(),
            "bending compliance should relax folded sheet back toward flat rest: before={z_before}, after={z_after}"
        );
    }

    #[test]
    fn destruction_redundant_anchors_keep_span_static_until_all_paths_sever() {
        let mut g = StrainDestructionGraph::new();
        // Left anchor (1), right anchor (2), center lintel (3) bonded to both.
        g.add_chunk(FractureChunkNode::new(1, Vec3::new(-2.0, 0.5, 0.0), Vec3::splat(0.5), 400.0, true));
        g.add_chunk(FractureChunkNode::new(2, Vec3::new(2.0, 0.5, 0.0), Vec3::splat(0.5), 400.0, true));
        g.add_chunk(FractureChunkNode::new(3, Vec3::new(0.0, 1.5, 0.0), Vec3::new(2.0, 0.4, 0.5), 600.0, false));
        assert!(g.add_bond(StrainBond::new(1, 3, 100.0, 1.0)));
        assert!(g.add_bond(StrainBond::new(2, 3, 100.0, 1.0)));

        // Sever left bond only: right anchor still holds lintel static!
        let r1 = g.apply_impact_impulse(Vec3::new(-1.0, 1.0, 0.0), Vec3::new(150.0, 0.0, 0.0), 0.5);
        assert_eq!(r1.bonds_severed, 1);
        assert_eq!(r1.active_island_count, 0);
        assert_eq!(r1.anchored_chunk_count, 3);

        // Sever right bond: now lintel (3) detaches as an active island.
        let r2 = g.apply_impact_impulse(Vec3::new(1.0, 1.0, 0.0), Vec3::new(150.0, 0.0, 0.0), 0.5);
        assert_eq!(r2.bonds_severed, 1);
        assert_eq!(r2.active_island_count, 1);
        assert_eq!(g.released_islands()[0].chunk_ids, vec![3]);
        assert!((g.anchored_mass() + g.released_islands()[0].mass_kg - g.total_mass()).abs() < 1e-4);
    }

    #[test]
    fn coachwork_plastic_dent_caps_at_max_crush_while_absorbing_energy() {
        let mut rig = CoachworkCrushRig::default();
        let huge = rig.apply_impact(CrushZone::RearCenter, 500_000.0, Vec3::NEG_Z);
        assert!(huge.exceeded_elastic_yield);
        assert!(
            (rig.zone(CrushZone::RearCenter).plastic_dent_m - rig.config.max_crush_m).abs() < 1e-5
        );
        assert!((rig.zone(CrushZone::RearCenter).normalized_crush - 1.0).abs() < 1e-5);
        assert!(matches!(
            rig.panel(CoachworkPanel::BumperRear).latch_state,
            PanelLatchState::Detached { .. }
        ));
        assert!(matches!(
            rig.panel(CoachworkPanel::Trunk).latch_state,
            PanelLatchState::Detached { .. }
        ));
    }

    #[test]
    fn xpbd_cloth_sphere_collider_pushes_particles_outside_radius() {
        let mut cloth = XpbdClothMesh::new_cape_grid(
            Vec3::new(-0.5, 2.0, 0.0),
            CapeGridConfig {
                cols: 4,
                rows: 4,
                spacing_m: 0.25,
                particle_mass_kg: 0.1,
                compliance_distance: 1e-5,
                compliance_bending: 1e-3,
                tether_scale: 1.05,
            },
        );
        let center = Vec3::new(-0.1, 1.4, 0.0);
        let radius = 0.35;
        cloth.colliders.push(ClothBodyCollider::Sphere {
            center,
            radius,
            friction: 0.3,
        });

        for _ in 0..40 {
            cloth.step(1.0 / 60.0, 6, Vec3::new(0.0, -9.81, 0.0), Vec3::ZERO);
        }

        for p in &cloth.particles {
            if !p.is_pinned() {
                assert!(
                    (p.position - center).length() >= radius - 1e-4,
                    "particle penetrated sphere collider"
                );
            }
        }
    }

    #[test]
    fn pendulum_web_reel_in_shortens_rope_and_pumps_speed() {
        let mut tether = PendulumWebTether::default();
        let anchor = Vec3::new(0.0, 40.0, 0.0);
        let mut pos = Vec3::new(25.0, 30.0, 0.0);
        let mut vel = Vec3::new(0.0, -4.0, 0.0);
        tether.attach(pos, anchor);
        let initial_len = tether.rope_length;

        let input = WebTetherInput {
            pump: 1.0,
            reel: 1.0,
            steer_dir: Vec3::ZERO,
            aim_dir: Vec3::X,
        };
        for _ in 0..45 {
            tether.step(&mut pos, &mut vel, &input, 1.0 / 60.0);
        }
        assert!(tether.rope_length < initial_len);
        assert!(vel.length() > 10.0);
    }
}
