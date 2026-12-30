//! Progressive Multi-Story Building Collapse & Vehicle Crush with Detachable Parts (`crush_collapse`).
//!
//! Clean-room `MPL-2.0` physics module complementing [`crate::destruction_cloth_crush`] with:
//! 1. **Multi-Story Structural Collapse Graph** ([`StructuralNode`], [`StructuralBeam`],
//!    [`BuildingCollapseSim`]):
//!    Top-down axial and lateral-shear load propagation from roof to foundation. Damaging or
//!    severing ground-floor columns redistributes weight onto surviving pillars and girders;
//!    exceeding axial or shear yield triggers cascading progressive collapse, spawning dynamic
//!    rigid debris chunks with **exact total mass conservation**
//!    (`intact_mass_kg() + debris_mass_kg() == initial_mass_kg()`) and collision impulse events.
//! 2. **Vehicle Perimeter Crush & Detachable Parts** ([`VehiclePartKind`], [`DetachablePart`],
//!    [`VehicleCrushBody`]):
//!    8-zone monotonic plastic body-panel crush clamped to the rigid chassis frame, coupled to
//!    10 detachable vehicle parts (hood, trunk, doors, bumpers, and 4 wheels). Partial latch
//!    failure swings hinged doors/hood/trunk open under aerodynamic and inertial torque; full
//!    hinge shear detaches parts into free rigid-body debris inheriting vehicle momentum plus
//!    impact impulse; wheel detachment degrades [`VehicleCrushBody::drive_stability`].

#![forbid(unsafe_code)]

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

// ============================================================================
// Canonical FNV-1a 64-bit State Digest Helper
// ============================================================================

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Clone, Copy, Debug)]
struct Fnv1a64 {
    hash: u64,
}

impl Fnv1a64 {
    const fn new() -> Self {
        Self {
            hash: FNV_OFFSET_BASIS,
        }
    }

    fn update_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.hash ^= u64::from(b);
            self.hash = self.hash.wrapping_mul(FNV_PRIME);
        }
    }

    fn update_u8(&mut self, value: u8) {
        self.update_bytes(&[value]);
    }

    fn update_bool(&mut self, value: bool) {
        self.update_u8(u8::from(value));
    }

    fn update_u32(&mut self, value: u32) {
        self.update_bytes(&value.to_le_bytes());
    }

    fn update_u64(&mut self, value: u64) {
        self.update_bytes(&value.to_le_bytes());
    }

    fn update_f32(&mut self, value: f32) {
        let canonical = if value == 0.0 { 0.0_f32 } else { value };
        self.update_bytes(&canonical.to_bits().to_le_bytes());
    }

    fn update_f64(&mut self, value: f64) {
        let canonical = if value == 0.0 { 0.0_f64 } else { value };
        self.update_bytes(&canonical.to_bits().to_le_bytes());
    }

    fn update_vec3(&mut self, value: Vec3) {
        self.update_f32(value.x);
        self.update_f32(value.y);
        self.update_f32(value.z);
    }

    const fn finish(self) -> u64 {
        self.hash
    }
}

// ============================================================================
// 1. Multi-Story Structural Collapse Graph
// ============================================================================

/// Structural role of a node in a multi-story building graph.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum StructuralNodeKind {
    /// Ground-anchored foundation footing (static, never collapses).
    Foundation,
    /// Load-bearing vertical column junction.
    Column,
    /// Floor slab junction transferring lateral and vertical loads.
    Slab,
    /// Top-story roof slab junction.
    Roof,
}

impl StructuralNodeKind {
    const fn discriminant(self) -> u8 {
        match self {
            Self::Foundation => 0,
            Self::Column => 1,
            Self::Slab => 2,
            Self::Roof => 3,
        }
    }
}

/// Structural member connecting two [`StructuralNode`]s.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum StructuralBeamKind {
    /// Vertical load-bearing column / pillar.
    Pillar,
    /// Horizontal or diagonal floor girder / tie beam.
    Girder,
}

impl StructuralBeamKind {
    const fn discriminant(self) -> u8 {
        match self {
            Self::Pillar => 0,
            Self::Girder => 1,
        }
    }
}

/// A structural mass node (foundation footing, column joint, floor slab, or roof node).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct StructuralNode {
    /// Unique deterministic node identifier.
    pub id: u32,
    /// Story index (`0` = foundation, `1..=N` = upper floors/roof).
    pub floor: u32,
    /// World-space centroid of the structural element.
    pub position: Vec3,
    /// Bounding half-extents in meters.
    pub half_extents: Vec3,
    /// Structural mass in kilograms (conserved verbatim on collapse).
    pub mass_kg: f32,
    /// Structural element kind.
    pub kind: StructuralNodeKind,
    /// Whether this node is still part of the intact standing structure.
    pub intact: bool,
    /// Computed downward vertical load (`N`) during the latest load solve.
    pub vertical_load_n: f32,
    /// Computed lateral shear load (`N`) during the latest load solve.
    pub shear_load_n: f32,
}

impl StructuralNode {
    /// Construct a new intact structural node.
    #[must_use]
    pub const fn new(
        id: u32,
        floor: u32,
        position: Vec3,
        half_extents: Vec3,
        mass_kg: f32,
        kind: StructuralNodeKind,
    ) -> Self {
        Self {
            id,
            floor,
            position,
            half_extents,
            mass_kg: if mass_kg > 0.0 { mass_kg } else { 0.0 },
            kind,
            intact: true,
            vertical_load_n: 0.0,
            shear_load_n: 0.0,
        }
    }

    /// Returns `true` if this node is a ground-anchored foundation footing.
    #[must_use]
    pub const fn is_foundation(&self) -> bool {
        matches!(self.kind, StructuralNodeKind::Foundation)
    }
}

/// Load-bearing beam (vertical pillar or horizontal girder) between two [`StructuralNode`]s.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct StructuralBeam {
    /// Unique deterministic beam identifier.
    pub id: u32,
    /// Lower (or first) connected node ID.
    pub node_a: u32,
    /// Upper (or second) connected node ID.
    pub node_b: u32,
    /// Pillar vs. girder classification.
    pub kind: StructuralBeamKind,
    /// Nominal axial load yield limit in Newtons.
    pub axial_yield_n: f32,
    /// Nominal shear load yield limit in Newtons.
    pub shear_yield_n: f32,
    /// Current axial load (`N`) computed during the latest solve.
    pub current_axial_n: f32,
    /// Current shear load (`N`) computed during the latest solve.
    pub current_shear_n: f32,
    /// Remaining structural health in `[0.0, 1.0]`.
    pub health: f32,
    /// Whether this beam is still intact and capable of carrying load.
    pub intact: bool,
}

impl StructuralBeam {
    /// Construct a new intact structural beam.
    #[must_use]
    pub const fn new(
        id: u32,
        node_a: u32,
        node_b: u32,
        kind: StructuralBeamKind,
        axial_yield_n: f32,
        shear_yield_n: f32,
    ) -> Self {
        Self {
            id,
            node_a,
            node_b,
            kind,
            axial_yield_n: if axial_yield_n > 0.0 {
                axial_yield_n
            } else {
                1.0
            },
            shear_yield_n: if shear_yield_n > 0.0 {
                shear_yield_n
            } else {
                1.0
            },
            current_axial_n: 0.0,
            current_shear_n: 0.0,
            health: 1.0,
            intact: true,
        }
    }

    /// Effective axial yield threshold scaled by remaining [`Self::health`].
    #[must_use]
    pub fn effective_axial_yield_n(&self) -> f32 {
        (self.axial_yield_n * self.health.clamp(0.0, 1.0)).max(0.0)
    }

    /// Effective shear yield threshold scaled by remaining [`Self::health`].
    #[must_use]
    pub fn effective_shear_yield_n(&self) -> f32 {
        (self.shear_yield_n * self.health.clamp(0.0, 1.0)).max(0.0)
    }

    /// Returns the opposite endpoint node ID if `node_id` is an endpoint of this beam.
    #[must_use]
    pub const fn other_node(&self, node_id: u32) -> Option<u32> {
        if self.node_a == node_id {
            Some(self.node_b)
        } else if self.node_b == node_id {
            Some(self.node_a)
        } else {
            None
        }
    }
}

/// Free dynamic rigid-body debris chunk released when a [`StructuralNode`] collapses.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CollapseDebrisChunk {
    /// Monotonic deterministic debris chunk identifier.
    pub id: u32,
    /// Original [`StructuralNode::id`] this chunk was released from.
    pub source_node_id: u32,
    /// Original floor level of the collapsed node.
    pub floor: u32,
    /// Current world-space position.
    pub position: Vec3,
    /// Current linear velocity (`m/s`).
    pub velocity: Vec3,
    /// Current angular velocity (`rad/s`).
    pub angular_velocity: Vec3,
    /// Half-extents in meters.
    pub half_extents: Vec3,
    /// Conserved mass in kilograms (exact copy of the collapsed node's mass).
    pub mass_kg: f32,
    /// Whether the debris chunk has settled onto the ground plane.
    pub resting: bool,
}

/// Classification of events emitted by [`BuildingCollapseSim`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum CollapseEventKind {
    /// A beam exceeded its axial or shear yield threshold and fractured.
    BeamYielded,
    /// A structural node lost foundation support and collapsed into dynamic debris.
    NodeCollapsed,
    /// A falling debris chunk struck the ground plane.
    DebrisGroundImpact,
    /// A falling debris chunk struck a lower intact structural node.
    DebrisSecondaryImpact,
}

impl CollapseEventKind {
    const fn discriminant(self) -> u8 {
        match self {
            Self::BeamYielded => 0,
            Self::NodeCollapsed => 1,
            Self::DebrisGroundImpact => 2,
            Self::DebrisSecondaryImpact => 3,
        }
    }
}

/// Collision or fracture impulse event emitted during building collapse simulation.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CollapseImpulseEvent {
    /// Simulation tick when the event occurred.
    pub tick: u64,
    /// Event category.
    pub kind: CollapseEventKind,
    /// Beam ID, node ID, or debris ID that originated the event.
    pub source_id: u32,
    /// World-space event location.
    pub position: Vec3,
    /// Impulse magnitude in Newton-seconds (`N*s`).
    pub impulse_ns: f32,
}

/// Progressive multi-story building collapse simulator with top-down axial/shear load
/// propagation, yield-driven cascading failure, and exact total mass conservation.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct BuildingCollapseSim {
    /// All structural nodes in canonical insertion/ID order.
    pub nodes: Vec<StructuralNode>,
    /// All structural beams (pillars and girders).
    pub beams: Vec<StructuralBeam>,
    /// Dynamic rigid debris chunks released by collapsed nodes.
    pub debris: Vec<CollapseDebrisChunk>,
    /// Recorded fracture and collision impulse events.
    pub events: Vec<CollapseImpulseEvent>,
    /// Downward gravitational acceleration magnitude (`m/s^2`).
    pub gravity: f32,
    /// World-space ground plane elevation (`m`).
    pub ground_y: f32,
    /// Ground restitution coefficient for debris impacts.
    pub debris_restitution: f32,
    /// Exact initial total mass (`kg`) across all structural nodes.
    initial_mass_kg: f64,
    /// Next deterministic debris chunk ID.
    next_debris_id: u32,
    /// Current fixed-timestep simulation tick.
    pub tick: u64,
}

impl Default for BuildingCollapseSim {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Internal Dense Indexing & CSR Scratch for BuildingCollapseSim
// ============================================================================

const EMPTY_NODE_IDX: u32 = u32::MAX;

#[inline]
fn hash_node_id(id: u32) -> usize {
    let mixed = (id ^ (id >> 16)).wrapping_mul(0x7feb_352d);
    (mixed ^ (mixed >> 15)) as usize
}

enum DenseNodeIndex {
    OneBased(usize),
    Table {
        mask: usize,
        entries: Vec<(u32, u32)>,
    },
}

impl DenseNodeIndex {
    fn from_nodes(nodes: &[StructuralNode]) -> Self {
        let len = nodes.len();
        if len < u32::MAX as usize
            && nodes
                .iter()
                .enumerate()
                .all(|(i, n)| n.id as usize == i + 1)
        {
            return Self::OneBased(len);
        }

        let cap = len.saturating_mul(2).max(8).next_power_of_two();
        let mask = cap - 1;
        let mut entries = vec![(0_u32, EMPTY_NODE_IDX); cap];
        for (idx, node) in nodes.iter().enumerate() {
            let mut slot = hash_node_id(node.id) & mask;
            loop {
                let entry = &mut entries[slot];
                if entry.1 == EMPTY_NODE_IDX || entry.0 == node.id {
                    // Last-writer-wins matches BTreeMap::from_iter on duplicate IDs.
                    *entry = (node.id, idx as u32);
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        Self::Table { mask, entries }
    }

    #[inline]
    fn canonical(&self, idx: usize, id: u32) -> usize {
        match self {
            Self::OneBased(_) => idx,
            Self::Table { .. } => self.get(id).unwrap_or(idx),
        }
    }

    #[inline]
    fn get(&self, id: u32) -> Option<usize> {
        match self {
            Self::OneBased(len) => {
                let idx = id.checked_sub(1)? as usize;
                (idx < *len).then_some(idx)
            }
            Self::Table { mask, entries } => {
                let mut slot = hash_node_id(id) & *mask;
                loop {
                    let (key, val) = entries[slot];
                    if val == EMPTY_NODE_IDX {
                        return None;
                    }
                    if key == id {
                        return Some(val as usize);
                    }
                    slot = (slot + 1) & *mask;
                }
            }
        }
    }
}

/// CSR adjacency over intact beams in strictly ascending `beam_idx` order per node.
struct CollapseAdj {
    offsets: Vec<usize>,
    edges: Vec<(usize, usize)>,
}

impl CollapseAdj {
    fn from_graph(
        nodes: &[StructuralNode],
        beams: &[StructuralBeam],
        node_index: &DenseNodeIndex,
    ) -> Self {
        let n = nodes.len();
        let mut offsets = vec![0_usize; n + 1];
        for beam in beams {
            if !beam.intact {
                continue;
            }
            let (Some(ia), Some(ib)) = (node_index.get(beam.node_a), node_index.get(beam.node_b))
            else {
                continue;
            };
            if !nodes[ia].intact || !nodes[ib].intact {
                continue;
            }
            offsets[ia + 1] += 1;
            if ib != ia {
                offsets[ib + 1] += 1;
            }
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut edges = vec![(0_usize, 0_usize); offsets[n]];
        let mut cursor = offsets[..n].to_vec();
        for (b_idx, beam) in beams.iter().enumerate() {
            if !beam.intact {
                continue;
            }
            let (Some(ia), Some(ib)) = (node_index.get(beam.node_a), node_index.get(beam.node_b))
            else {
                continue;
            };
            if !nodes[ia].intact || !nodes[ib].intact {
                continue;
            }
            edges[cursor[ia]] = (b_idx, ib);
            cursor[ia] += 1;
            if ib != ia {
                edges[cursor[ib]] = (b_idx, ia);
                cursor[ib] += 1;
            }
        }
        Self { offsets, edges }
    }

    #[inline]
    fn slice(&self, node_idx: usize) -> &[(usize, usize)] {
        &self.edges[self.offsets[node_idx]..self.offsets[node_idx + 1]]
    }
}

struct CollapseStepScratch {
    dist: Vec<u32>,
    queue: Vec<usize>,
    order: Vec<usize>,
    downward: Vec<(usize, usize, f32)>,
    lateral: Vec<(usize, usize, f32)>,
    collapsed_mask: Vec<bool>,
}

impl CollapseStepScratch {
    fn new(node_count: usize) -> Self {
        Self {
            dist: vec![u32::MAX; node_count],
            queue: Vec::with_capacity(node_count),
            order: Vec::with_capacity(node_count),
            downward: Vec::with_capacity(8),
            lateral: Vec::with_capacity(8),
            collapsed_mask: vec![false; node_count],
        }
    }
}

impl BuildingCollapseSim {
    /// Construct an empty building collapse simulation with Earth gravity (`9.81 m/s^2`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            beams: Vec::new(),
            debris: Vec::new(),
            events: Vec::new(),
            gravity: 9.81,
            ground_y: 0.0,
            debris_restitution: 0.22,
            initial_mass_kg: 0.0,
            next_debris_id: 1,
            tick: 0,
        }
    }

    /// Build a regular multi-story grid building (`cols_x` x `cols_z` columns, `stories` above
    /// foundation `floor = 0`).
    ///
    /// - Floor `0` consists of `Foundation` footings at `y = 0.0`.
    /// - Floors `1..stories` are `Slab` nodes; floor `stories` consists of `Roof` nodes.
    /// - Vertical `Pillar` beams connect `(x, z, f)` to `(x, z, f + 1)`.
    /// - Horizontal `Girder` beams connect adjacent nodes on each elevated floor `f >= 1`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new_multi_story_grid(
        cols_x: u32,
        cols_z: u32,
        stories: u32,
        bay_spacing_m: f32,
        story_height_m: f32,
        node_mass_kg: f32,
        pillar_axial_yield_n: f32,
        girder_shear_yield_n: f32,
    ) -> Self {
        let mut sim = Self::new();
        let cols_x = cols_x.max(1);
        let cols_z = cols_z.max(1);
        let stories = stories.max(1);

        let node_count = ((stories + 1) * cols_x * cols_z) as usize;
        let pillar_count = (stories * cols_x * cols_z) as usize;
        let girder_count = (stories * ((cols_x - 1) * cols_z + cols_x * (cols_z - 1))) as usize;
        sim.nodes.reserve(node_count);
        sim.beams.reserve(pillar_count + girder_count);
        let grid_id = |ix: u32, iz: u32, floor: u32| -> u32 {
            (floor * cols_x + ix) * cols_z + iz + 1
        };
        let mut next_node_id = 1_u32;

        for floor in 0..=stories {
            let kind = if floor == 0 {
                StructuralNodeKind::Foundation
            } else if floor == stories {
                StructuralNodeKind::Roof
            } else {
                StructuralNodeKind::Slab
            };
            let y = floor as f32 * story_height_m;
            for ix in 0..cols_x {
                for iz in 0..cols_z {
                    let pos = Vec3::new(ix as f32 * bay_spacing_m, y, iz as f32 * bay_spacing_m);
                    let half_extents = Vec3::new(
                        (bay_spacing_m * 0.35).max(0.4),
                        (story_height_m * 0.2).max(0.25),
                        (bay_spacing_m * 0.35).max(0.4),
                    );
                    sim.add_node(StructuralNode::new(
                        next_node_id,
                        floor,
                        pos,
                        half_extents,
                        node_mass_kg,
                        kind,
                    ));
                    next_node_id += 1;
                }
            }
        }

        let mut next_beam_id = 1_u32;

        // Vertical load-bearing pillars between consecutive floors.
        for floor in 0..stories {
            for ix in 0..cols_x {
                for iz in 0..cols_z {
                    let a = grid_id(ix, iz, floor);
                    let b = grid_id(ix, iz, floor + 1);
                    sim.add_beam(StructuralBeam::new(
                        next_beam_id,
                        a,
                        b,
                        StructuralBeamKind::Pillar,
                        pillar_axial_yield_n,
                        pillar_axial_yield_n * 0.5,
                    ));
                    next_beam_id += 1;
                }
            }
        }

        // Horizontal floor/roof girders connecting neighboring columns on each elevated floor.
        for floor in 1..=stories {
            for ix in 0..cols_x {
                for iz in 0..cols_z {
                    let a = grid_id(ix, iz, floor);
                    if ix + 1 < cols_x {
                        let b = grid_id(ix + 1, iz, floor);
                        sim.add_beam(StructuralBeam::new(
                            next_beam_id,
                            a,
                            b,
                            StructuralBeamKind::Girder,
                            girder_shear_yield_n * 1.5,
                            girder_shear_yield_n,
                        ));
                        next_beam_id += 1;
                    }
                    if iz + 1 < cols_z {
                        let b = grid_id(ix, iz + 1, floor);
                        sim.add_beam(StructuralBeam::new(
                            next_beam_id,
                            a,
                            b,
                            StructuralBeamKind::Girder,
                            girder_shear_yield_n * 1.5,
                            girder_shear_yield_n,
                        ));
                        next_beam_id += 1;
                    }
                }
            }
        }

        sim
    }

    /// Add a structural node to the building graph and update the conserved initial mass.
    pub fn add_node(&mut self, node: StructuralNode) {
        self.initial_mass_kg += f64::from(node.mass_kg);
        self.nodes.push(node);
    }

    /// Add a structural beam connecting two existing nodes.
    pub fn add_beam(&mut self, beam: StructuralBeam) {
        self.beams.push(beam);
    }

    /// Initial conserved total mass (`kg`) of the building.
    #[must_use]
    pub const fn initial_mass_kg(&self) -> f64 {
        self.initial_mass_kg
    }

    /// Exact sum of intact structural node masses (`kg`).
    #[must_use]
    pub fn intact_mass_kg(&self) -> f64 {
        self.nodes
            .iter()
            .filter(|n| n.intact)
            .map(|n| f64::from(n.mass_kg))
            .sum()
    }

    /// Exact sum of released dynamic debris chunk masses (`kg`).
    #[must_use]
    pub fn debris_mass_kg(&self) -> f64 {
        self.debris.iter().map(|d| f64::from(d.mass_kg)).sum()
    }

    /// Total mass (`kg`) across intact structure and released debris.
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.intact_mass_kg() + self.debris_mass_kg()
    }

    /// Count of currently intact non-foundation structural nodes.
    #[must_use]
    pub fn intact_superstructure_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| n.intact && !n.is_foundation())
            .count()
    }

    /// Count of currently intact beams.
    #[must_use]
    pub fn intact_beam_count(&self) -> usize {
        self.beams.iter().filter(|b| b.intact).count()
    }

    /// Return all ground-floor pillar beam IDs (beams connecting floor `0` to floor `1`).
    #[must_use]
    pub fn ground_pillar_ids(&self) -> Vec<u32> {
        let node_index = DenseNodeIndex::from_nodes(&self.nodes);
        self.beams
            .iter()
            .filter(|b| {
                if b.kind != StructuralBeamKind::Pillar {
                    return false;
                }
                let (Some(ia), Some(ib)) =
                    (node_index.get(b.node_a), node_index.get(b.node_b))
                else {
                    return false;
                };
                matches!(
                    (self.nodes[ia].floor, self.nodes[ib].floor),
                    (0, 1) | (1, 0)
                )
            })
            .map(|b| b.id)
            .collect()
    }

    /// Damage a structural beam by `damage_fraction` in `[0.0, 1.0]`. Severs it if health reaches `0.0`.
    pub fn damage_beam(&mut self, beam_id: u32, damage_fraction: f32) -> bool {
        let dmg = damage_fraction.clamp(0.0, 1.0);
        let Some(beam) = self.beams.iter_mut().find(|b| b.id == beam_id) else {
            return false;
        };
        if !beam.intact {
            return false;
        }
        beam.health = (beam.health - dmg).max(0.0);
        if beam.health <= 0.0 {
            beam.intact = false;
            return true;
        }
        false
    }

    /// Immediately sever a structural beam (sets `health = 0.0`, `intact = false`).
    pub fn sever_beam(&mut self, beam_id: u32) -> bool {
        self.damage_beam(beam_id, 1.0)
    }

    /// Apply a radial blast centered at `center`, damaging/severing beams within `radius`
    /// and pushing existing debris outward.
    pub fn apply_blast(&mut self, center: Vec3, radius: f32, impulse_ns: f32) {
        if radius <= 1e-6 || impulse_ns <= 0.0 {
            return;
        }
        let node_index = DenseNodeIndex::from_nodes(&self.nodes);

        for beam in &mut self.beams {
            if !beam.intact {
                continue;
            }
            let Some(ia) = node_index.get(beam.node_a) else {
                continue;
            };
            let Some(ib) = node_index.get(beam.node_b) else {
                continue;
            };
            let pa = self.nodes[ia].position;
            let pb = self.nodes[ib].position;
            let midpoint = (pa + pb) * 0.5;
            let dist = (midpoint - center).length();
            if dist <= radius {
                let falloff = 1.0 - (dist / radius);
                let effective_impulse = impulse_ns * falloff;
                let dmg = (effective_impulse / beam.axial_yield_n.max(1.0)).clamp(0.0, 1.0);
                beam.health = (beam.health - dmg).max(0.0);
                if beam.health <= 0.0 {
                    beam.intact = false;
                }
            }
        }

        for chunk in &mut self.debris {
            let delta = chunk.position - center;
            let dist = delta.length();
            if dist <= radius && chunk.mass_kg > 0.0 {
                let dir = if dist > 1e-5 { delta / dist } else { Vec3::Y };
                let falloff = 1.0 - (dist / radius);
                chunk.velocity += dir * (impulse_ns * falloff / chunk.mass_kg);
                chunk.resting = false;
            }
        }
    }

    /// Advance the building collapse simulation by one fixed timestep `dt` (seconds).
    pub fn step(&mut self, dt: f32) {
        let dt = dt.max(0.0);
        self.tick += 1;

        // 1. Cascading static load propagation & yield solver over flat dense CSR buffers.
        let node_index = DenseNodeIndex::from_nodes(&self.nodes);
        let adj = CollapseAdj::from_graph(&self.nodes, &self.beams, &node_index);
        let mut scratch = CollapseStepScratch::new(self.nodes.len());
        let mut dist_valid = false;
        let max_cascade_passes = self.nodes.len().clamp(4, 32);
        for _ in 0..max_cascade_passes {
            if !dist_valid {
                self.compute_foundation_distances_into(&node_index, &adj, &mut scratch);
                dist_valid = true;
            }
            let yielded_any =
                self.propagate_loads_and_check_yield(&node_index, &adj, &mut scratch, dt);
            if yielded_any {
                self.compute_foundation_distances_into(&node_index, &adj, &mut scratch);
            }
            let collapsed_any = self.collapse_unsupported_nodes(&node_index, &mut scratch);
            if collapsed_any {
                dist_valid = false;
            }
            if !yielded_any && !collapsed_any {
                break;
            }
        }

        // 2. Integrate free dynamic debris chunks and resolve ground + secondary impacts.
        self.integrate_debris(dt);
    }

    /// Top-down axial & lateral-shear load propagation from roof to foundation.
    /// Returns `true` if one or more beams exceeded yield and fractured.
    fn propagate_loads_and_check_yield(
        &mut self,
        node_index: &DenseNodeIndex,
        adj: &CollapseAdj,
        scratch: &mut CollapseStepScratch,
        dt: f32,
    ) -> bool {
        // Reset per-pass loads.
        for node in &mut self.nodes {
            if node.intact {
                node.vertical_load_n = node.mass_kg * self.gravity;
                node.shear_load_n = 0.0;
            } else {
                node.vertical_load_n = 0.0;
                node.shear_load_n = 0.0;
            }
        }
        for beam in &mut self.beams {
            beam.current_axial_n = 0.0;
            beam.current_shear_n = 0.0;
        }

        // Collect intact non-foundation node indices sorted by descending floor (top-down),
        // breaking ties by descending distance-to-foundation (so cantilevered nodes transfer
        // load laterally before supported neighbors propagate downward), then by node ID.
        scratch.order.clear();
        for (idx, n) in self.nodes.iter().enumerate() {
            if n.intact && !n.is_foundation() {
                scratch.order.push(idx);
            }
        }

        let nodes_ref = &self.nodes;
        let dist_ref = &scratch.dist;
        scratch.order.sort_by(|&a, &b| {
            let na = &nodes_ref[a];
            let nb = &nodes_ref[b];
            let da = dist_ref[node_index.canonical(a, na.id)];
            let db = dist_ref[node_index.canonical(b, nb.id)];
            nb.floor
                .cmp(&na.floor)
                .then_with(|| db.cmp(&da))
                .then_with(|| na.id.cmp(&nb.id))
        });

        for &idx in &scratch.order {
            let node_id = self.nodes[idx].id;
            let node_floor = self.nodes[idx].floor;
            let node_pos = self.nodes[idx].position;
            let load_n = self.nodes[idx].vertical_load_n;
            if load_n <= 0.0 {
                continue;
            }

            // Collect intact downward beams (strictly lower intact node) and lateral beams
            // closer to foundation in ascending `beam_idx` order from CSR adjacency.
            scratch.downward.clear();
            scratch.lateral.clear();
            let canon_idx = node_index.canonical(idx, node_id);
            let my_dist = scratch.dist[canon_idx];

            for &(b_idx, other_idx) in adj.slice(canon_idx) {
                let beam = &self.beams[b_idx];
                if !beam.intact {
                    continue;
                }
                let other = &self.nodes[other_idx];
                if !other.intact {
                    continue;
                }

                if other.floor < node_floor {
                    let cap = beam.effective_axial_yield_n().max(1.0);
                    scratch.downward.push((b_idx, other_idx, cap));
                } else if other.floor == node_floor && scratch.dist[other_idx] < my_dist {
                    let cap = beam.effective_shear_yield_n().max(1.0);
                    scratch.lateral.push((b_idx, other_idx, cap));
                }
            }

            if !scratch.downward.is_empty() {
                let total_cap: f32 = scratch.downward.iter().map(|(_, _, c)| *c).sum();
                for &(b_idx, other_idx, cap) in &scratch.downward {
                    let share = load_n * (cap / total_cap);
                    let delta = node_pos - self.nodes[other_idx].position;
                    let horiz = (delta.x * delta.x + delta.z * delta.z).sqrt();
                    let vert = delta.y.abs().max(1e-4);
                    let shear_ratio = (horiz / vert).clamp(0.0, 2.0);
                    let shear_share = share * shear_ratio;

                    self.beams[b_idx].current_axial_n += share;
                    self.beams[b_idx].current_shear_n += shear_share;
                    self.nodes[other_idx].vertical_load_n += share;
                    self.nodes[other_idx].shear_load_n += shear_share;
                }
            } else if !scratch.lateral.is_empty() {
                // No vertical pillar directly beneath this node: redistribute load laterally
                // across girders toward nodes closer to the foundation!
                let total_cap: f32 = scratch.lateral.iter().map(|(_, _, c)| *c).sum();
                for &(b_idx, other_idx, cap) in &scratch.lateral {
                    let share = load_n * (cap / total_cap);
                    self.beams[b_idx].current_shear_n += share;
                    self.beams[b_idx].current_axial_n += share * 0.35;
                    self.nodes[other_idx].vertical_load_n += share;
                    self.nodes[other_idx].shear_load_n += share;
                }
            }
        }

        // Check yield criteria on all intact beams.
        let mut yielded_any = false;
        let impulse_dt = dt.max(1.0 / 120.0);

        for beam in &mut self.beams {
            if !beam.intact {
                continue;
            }
            let axial_limit = beam.effective_axial_yield_n();
            let shear_limit = beam.effective_shear_yield_n();
            let overloaded =
                beam.current_axial_n > axial_limit || beam.current_shear_n > shear_limit;
            if overloaded {
                beam.intact = false;
                beam.health = 0.0;
                yielded_any = true;

                let pos_a = node_index
                    .get(beam.node_a)
                    .map_or(Vec3::ZERO, |i| self.nodes[i].position);
                let pos_b = node_index
                    .get(beam.node_b)
                    .map_or(Vec3::ZERO, |i| self.nodes[i].position);
                let peak_load = beam.current_axial_n.max(beam.current_shear_n);

                self.events.push(CollapseImpulseEvent {
                    tick: self.tick,
                    kind: CollapseEventKind::BeamYielded,
                    source_id: beam.id,
                    position: (pos_a + pos_b) * 0.5,
                    impulse_ns: peak_load * impulse_dt,
                });
            }
        }

        yielded_any
    }

    /// BFS shortest hop distance from any intact `Foundation` node over intact beams.
    fn compute_foundation_distances_into(
        &self,
        node_index: &DenseNodeIndex,
        adj: &CollapseAdj,
        scratch: &mut CollapseStepScratch,
    ) {
        scratch.dist.fill(u32::MAX);
        scratch.queue.clear();

        for (idx, node) in self.nodes.iter().enumerate() {
            if node.intact && node.is_foundation() {
                let canon = node_index.canonical(idx, node.id);
                if scratch.dist[canon] == u32::MAX {
                    scratch.dist[canon] = 0;
                    scratch.queue.push(canon);
                }
            }
        }

        let mut head = 0_usize;
        while head < scratch.queue.len() {
            let curr = scratch.queue[head];
            head += 1;
            let next_d = scratch.dist[curr] + 1;
            for &(b_idx, nbr) in adj.slice(curr) {
                if self.beams[b_idx].intact
                    && self.nodes[nbr].intact
                    && scratch.dist[nbr] == u32::MAX
                {
                    scratch.dist[nbr] = next_d;
                    scratch.queue.push(nbr);
                }
            }
        }
    }

    /// Collapse any intact non-foundation node that no longer has an intact path to foundation,
    /// transferring its exact mass into a dynamic [`CollapseDebrisChunk`].
    fn collapse_unsupported_nodes(
        &mut self,
        node_index: &DenseNodeIndex,
        scratch: &mut CollapseStepScratch,
    ) -> bool {
        let mut any_collapsed = false;
        scratch.collapsed_mask.fill(false);

        for (idx, node) in self.nodes.iter_mut().enumerate() {
            if !node.intact || node.is_foundation() {
                continue;
            }
            if scratch.dist[node_index.canonical(idx, node.id)] == u32::MAX {
                node.intact = false;
                scratch.collapsed_mask[node_index.canonical(idx, node.id)] = true;
                any_collapsed = true;

                let debris_id = self.next_debris_id;
                self.next_debris_id += 1;

                // Deterministic outward scatter impulse from node ID parity so debris fans out
                // naturally without any non-deterministic RNG.
                let angle = (node.id as f32) * 1.618_034;
                let scatter = Vec3::new(angle.cos() * 0.65, -0.35, angle.sin() * 0.65);

                self.debris.push(CollapseDebrisChunk {
                    id: debris_id,
                    source_node_id: node.id,
                    floor: node.floor,
                    position: node.position,
                    velocity: scatter,
                    angular_velocity: Vec3::new(angle.sin() * 0.9, 0.25, -angle.cos() * 0.9),
                    half_extents: node.half_extents,
                    mass_kg: node.mass_kg,
                    resting: false,
                });

                self.events.push(CollapseImpulseEvent {
                    tick: self.tick,
                    kind: CollapseEventKind::NodeCollapsed,
                    source_id: node.id,
                    position: node.position,
                    impulse_ns: node.mass_kg * scatter.length(),
                });
            }
        }

        if !any_collapsed {
            return false;
        }

        // Sever any remaining beams attached to newly collapsed nodes.
        for beam in &mut self.beams {
            if !beam.intact {
                continue;
            }
            let a_dead = node_index
                .get(beam.node_a)
                .is_some_and(|i| scratch.collapsed_mask[i]);
            let b_dead = node_index
                .get(beam.node_b)
                .is_some_and(|i| scratch.collapsed_mask[i]);
            if a_dead || b_dead {
                beam.intact = false;
                beam.health = 0.0;
            }
        }

        true
    }

    /// Integrate dynamic debris chunks under gravity, emitting ground and secondary impact events.
    fn integrate_debris(&mut self, dt: f32) {
        if dt <= 0.0 {
            return;
        }

        let mut secondary_hits: Vec<(u32, Vec3, f32)> = Vec::new();

        for chunk in &mut self.debris {
            if chunk.resting {
                continue;
            }

            chunk.velocity.y -= self.gravity * dt;
            chunk.position += chunk.velocity * dt;

            // Ground plane collision.
            let min_y = self.ground_y + chunk.half_extents.y;
            if chunk.position.y <= min_y && chunk.velocity.y < 0.0 {
                let impact_speed = -chunk.velocity.y;
                let impulse = chunk.mass_kg * impact_speed * (1.0 + self.debris_restitution);
                chunk.position.y = min_y;
                chunk.velocity.y = impact_speed * self.debris_restitution;
                chunk.velocity.x *= 0.65;
                chunk.velocity.z *= 0.65;
                chunk.angular_velocity *= 0.65;

                if impulse > 1.0 {
                    self.events.push(CollapseImpulseEvent {
                        tick: self.tick,
                        kind: CollapseEventKind::DebrisGroundImpact,
                        source_id: chunk.id,
                        position: chunk.position,
                        impulse_ns: impulse,
                    });
                }

                if chunk.velocity.length() < 0.25 {
                    chunk.velocity = Vec3::ZERO;
                    chunk.angular_velocity = Vec3::ZERO;
                    chunk.resting = true;
                }
            }

            // Secondary collision check against lower intact superstructure nodes.
            if chunk.velocity.y < -1.5 {
                for node in &self.nodes {
                    if !node.intact || node.is_foundation() || node.floor >= chunk.floor {
                        continue;
                    }
                    let d = (chunk.position - node.position).abs();
                    let sum_ext = chunk.half_extents + node.half_extents;
                    if d.x <= sum_ext.x && d.y <= sum_ext.y && d.z <= sum_ext.z {
                        let impulse = chunk.mass_kg * (-chunk.velocity.y) * 0.5;
                        secondary_hits.push((node.id, node.position, impulse));
                        chunk.velocity.y *= 0.5;
                        break;
                    }
                }
            }
        }

        for (hit_node_id, pos, impulse) in secondary_hits {
            self.events.push(CollapseImpulseEvent {
                tick: self.tick,
                kind: CollapseEventKind::DebrisSecondaryImpact,
                source_id: hit_node_id,
                position: pos,
                impulse_ns: impulse,
            });
            for beam in &mut self.beams {
                if beam.intact && (beam.node_a == hit_node_id || beam.node_b == hit_node_id) {
                    let dmg = (impulse / beam.axial_yield_n.max(1.0)).clamp(0.0, 0.5);
                    beam.health = (beam.health - dmg).max(0.0);
                    if beam.health <= 0.0 {
                        beam.intact = false;
                    }
                }
            }
        }
    }

    /// Canonical FNV-1a 64-bit state digest for deterministic verification.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut hasher = Fnv1a64::new();
        hasher.update_u64(self.tick);
        hasher.update_f64(self.initial_mass_kg);
        hasher.update_u32(self.nodes.len() as u32);
        for n in &self.nodes {
            hasher.update_u32(n.id);
            hasher.update_u32(n.floor);
            hasher.update_u8(n.kind.discriminant());
            hasher.update_bool(n.intact);
            hasher.update_vec3(n.position);
            hasher.update_f32(n.mass_kg);
            hasher.update_f32(n.vertical_load_n);
            hasher.update_f32(n.shear_load_n);
        }
        hasher.update_u32(self.beams.len() as u32);
        for b in &self.beams {
            hasher.update_u32(b.id);
            hasher.update_u8(b.kind.discriminant());
            hasher.update_bool(b.intact);
            hasher.update_f32(b.health);
            hasher.update_f32(b.current_axial_n);
            hasher.update_f32(b.current_shear_n);
        }
        hasher.update_u32(self.debris.len() as u32);
        for d in &self.debris {
            hasher.update_u32(d.id);
            hasher.update_u32(d.source_node_id);
            hasher.update_vec3(d.position);
            hasher.update_vec3(d.velocity);
            hasher.update_vec3(d.angular_velocity);
            hasher.update_f32(d.mass_kg);
            hasher.update_bool(d.resting);
        }
        hasher.update_u32(self.events.len() as u32);
        for e in &self.events {
            hasher.update_u64(e.tick);
            hasher.update_u8(e.kind.discriminant());
            hasher.update_u32(e.source_id);
            hasher.update_vec3(e.position);
            hasher.update_f32(e.impulse_ns);
        }
        hasher.finish()
    }
}

// ============================================================================
// 2. Vehicle Perimeter Crush & Detachable Parts
// ============================================================================

/// Number of perimeter body-panel crush zones around a vehicle chassis.
pub const PERIMETER_CRUSH_ZONE_COUNT: usize = 8;

/// Detachable body panels and wheel assemblies on a [`VehicleCrushBody`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum VehiclePartKind {
    Hood,
    Trunk,
    FrontLeftDoor,
    FrontRightDoor,
    FrontBumper,
    RearBumper,
    WheelFL,
    WheelFR,
    WheelRL,
    WheelRR,
}

impl VehiclePartKind {
    const fn discriminant(self) -> u8 {
        match self {
            Self::Hood => 0,
            Self::Trunk => 1,
            Self::FrontLeftDoor => 2,
            Self::FrontRightDoor => 3,
            Self::FrontBumper => 4,
            Self::RearBumper => 5,
            Self::WheelFL => 6,
            Self::WheelFR => 7,
            Self::WheelRL => 8,
            Self::WheelRR => 9,
        }
    }

    /// Returns `true` for the four road wheel assemblies.
    #[must_use]
    pub const fn is_wheel(self) -> bool {
        matches!(
            self,
            Self::WheelFL | Self::WheelFR | Self::WheelRL | Self::WheelRR
        )
    }

    /// Returns `true` for hinged panels that swing open on partial latch failure.
    #[must_use]
    pub const fn is_hinged_panel(self) -> bool {
        matches!(
            self,
            Self::Hood | Self::Trunk | Self::FrontLeftDoor | Self::FrontRightDoor
        )
    }
}

/// Latch and hinge attachment state of a [`DetachablePart`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum PartLatchState {
    /// Securely latched and flush with the vehicle body.
    Latched,
    /// Latch has failed while hinges still hold; the panel swings open freely.
    UnlatchedSwinging,
    /// Hinges/mounts have sheared completely; part has spawned as free debris.
    Detached,
}

impl PartLatchState {
    const fn discriminant(self) -> u8 {
        match self {
            Self::Latched => 0,
            Self::UnlatchedSwinging => 1,
            Self::Detached => 2,
        }
    }
}

/// One of the 8 perimeter body-panel crush zones on a [`VehicleCrushBody`].
///
/// Zone indexing (clockwise from front-left in vehicle local space where `+Z` is forward and `+X`
/// is right):
/// - `0`: Front-Left
/// - `1`: Front-Center
/// - `2`: Front-Right
/// - `3`: Side-Right
/// - `4`: Rear-Right
/// - `5`: Rear-Center
/// - `6`: Rear-Left
/// - `7`: Side-Left
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PerimeterCrushZone {
    /// Zone index in `0..8`.
    pub index: usize,
    /// Monotonically non-decreasing plastic dent depth in meters (`0.0..=max_dent_m`).
    pub dent_depth_m: f32,
    /// Rigid chassis frame crush stop limit in meters.
    pub max_dent_m: f32,
    /// Plastic stiffness coefficient (`J/m` energy required per meter of dent).
    pub energy_per_meter_j: f32,
    /// Cumulative plastic deformation energy absorbed in Joules.
    pub absorbed_energy_j: f32,
}

impl PerimeterCrushZone {
    #[must_use]
    const fn new(index: usize, max_dent_m: f32, energy_per_meter_j: f32) -> Self {
        Self {
            index,
            dent_depth_m: 0.0,
            max_dent_m,
            energy_per_meter_j,
            absorbed_energy_j: 0.0,
        }
    }

    /// Normalized crush ratio in `[0.0, 1.0]`.
    #[must_use]
    pub fn crush_ratio(&self) -> f32 {
        if self.max_dent_m <= 0.0 {
            0.0
        } else {
            (self.dent_depth_m / self.max_dent_m).clamp(0.0, 1.0)
        }
    }
}

/// Detachable body panel or wheel mounted to a [`VehicleCrushBody`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct DetachablePart {
    /// Part classification.
    pub kind: VehiclePartKind,
    /// Part mass in kilograms.
    pub mass_kg: f32,
    /// Hinge or hub anchor offset in vehicle local space (`+Z` forward, `+X` right, `+Y` up).
    pub local_anchor: Vec3,
    /// Hinge rotation axis in vehicle local space.
    pub hinge_axis: Vec3,
    /// Maximum open swing angle in radians when unlatched.
    pub max_swing_rad: f32,
    /// Current open swing angle in radians (`0.0` = closed).
    pub swing_angle_rad: f32,
    /// Current angular velocity around [`Self::hinge_axis`] (`rad/s`).
    pub swing_angular_vel: f32,
    /// Remaining latch health in `[0.0, 1.0]`. Reaching `0.0` triggers `UnlatchedSwinging`.
    pub latch_health: f32,
    /// Remaining hinge/mount health in `[0.0, 1.0]`. Reaching `0.0` triggers `Detached`.
    pub hinge_health: f32,
    /// Latch damage threshold energy in Joules.
    pub latch_energy_j: f32,
    /// Full hinge shear threshold energy in Joules.
    pub hinge_energy_j: f32,
    /// Primary perimeter crush zone index (`0..8`) coupled to this part.
    pub crush_zone_index: usize,
    /// Current attachment state.
    pub state: PartLatchState,
}

/// Free rigid-body debris spawned when a [`DetachablePart`] shears off a vehicle.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct DetachedPartDebris {
    /// Which vehicle part detached.
    pub kind: VehiclePartKind,
    /// Conserved mass in kilograms.
    pub mass_kg: f32,
    /// World-space position.
    pub position: Vec3,
    /// World-space linear velocity (`m/s`), initialized from vehicle velocity + impact impulse.
    pub velocity: Vec3,
    /// World-space angular velocity (`rad/s`).
    pub angular_velocity: Vec3,
    /// Whether this debris piece has settled on the ground.
    pub resting: bool,
}

/// Classification of vehicle crush and detachment events.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum VehicleCrushEventKind {
    /// A perimeter crush zone plastically deformed.
    ZoneCrushed,
    /// A hinged panel's latch failed and it began swinging open.
    PartLatchFailed,
    /// A panel or wheel sheared completely off into free rigid-body debris.
    PartDetached,
}

impl VehicleCrushEventKind {
    const fn discriminant(self) -> u8 {
        match self {
            Self::ZoneCrushed => 0,
            Self::PartLatchFailed => 1,
            Self::PartDetached => 2,
        }
    }
}

/// Event emitted by [`VehicleCrushBody`] on crush, latch failure, or part shear.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct VehicleCrushEvent {
    /// Simulation tick when the event occurred.
    pub tick: u64,
    /// Event classification.
    pub kind: VehicleCrushEventKind,
    /// Perimeter crush zone index (`0..8`) if applicable.
    pub zone_index: Option<usize>,
    /// Affected vehicle part if applicable.
    pub part: Option<VehiclePartKind>,
    /// Impact impulse magnitude (`N*s`).
    pub impulse_ns: f32,
}

/// Vehicle rigid body with 8-zone monotonic perimeter crush, hinged panel latch failure,
/// full-shear part detachment with momentum inheritance, and wheel-loss drive stability.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct VehicleCrushBody {
    /// World-space chassis position.
    pub position: Vec3,
    /// World-space chassis linear velocity (`m/s`).
    pub velocity: Vec3,
    /// World-space chassis angular velocity (`rad/s`).
    pub angular_velocity: Vec3,
    /// Bare chassis frame mass in kilograms (excluding detachable parts).
    pub chassis_mass_kg: f32,
    /// 8 perimeter body-panel crush zones.
    pub crush_zones: [PerimeterCrushZone; PERIMETER_CRUSH_ZONE_COUNT],
    /// All 10 detachable vehicle panels and wheels.
    pub parts: Vec<DetachablePart>,
    /// Free rigid-body debris pieces spawned from detached parts.
    pub detached_debris: Vec<DetachedPartDebris>,
    /// Recorded crush, latch-failure, and detachment events.
    pub events: Vec<VehicleCrushEvent>,
    /// Downward gravity magnitude (`m/s^2`) for detached debris.
    pub gravity: f32,
    /// World-space ground plane elevation (`m`).
    pub ground_y: f32,
    /// Exact initial mass (`kg`) of chassis + all 10 attached parts.
    initial_mass_kg: f64,
    /// Current fixed-timestep simulation tick.
    pub tick: u64,
}

impl Default for VehicleCrushBody {
    fn default() -> Self {
        Self::new_sedan(Vec3::new(0.0, 0.7, 0.0), Vec3::ZERO)
    }
}

impl VehicleCrushBody {
    /// Construct a standard 1,450 kg sedan with 8 perimeter crush zones and 10 detachable parts.
    #[must_use]
    pub fn new_sedan(position: Vec3, velocity: Vec3) -> Self {
        let chassis_mass_kg = 1190.0_f32;
        let crush_zones = [
            PerimeterCrushZone::new(0, 0.42, 42_000.0), // FrontLeft
            PerimeterCrushZone::new(1, 0.55, 50_000.0), // FrontCenter
            PerimeterCrushZone::new(2, 0.42, 42_000.0), // FrontRight
            PerimeterCrushZone::new(3, 0.30, 38_000.0), // SideRight
            PerimeterCrushZone::new(4, 0.40, 40_000.0), // RearRight
            PerimeterCrushZone::new(5, 0.48, 45_000.0), // RearCenter
            PerimeterCrushZone::new(6, 0.40, 40_000.0), // RearLeft
            PerimeterCrushZone::new(7, 0.30, 38_000.0), // SideLeft
        ];

        let parts = vec![
            DetachablePart {
                kind: VehiclePartKind::Hood,
                mass_kg: 24.0,
                local_anchor: Vec3::new(0.0, 0.45, 1.35),
                hinge_axis: Vec3::X,
                max_swing_rad: 1.05,
                swing_angle_rad: 0.0,
                swing_angular_vel: 0.0,
                latch_health: 1.0,
                hinge_health: 1.0,
                latch_energy_j: 9_000.0,
                hinge_energy_j: 26_000.0,
                crush_zone_index: 1,
                state: PartLatchState::Latched,
            },
            DetachablePart {
                kind: VehiclePartKind::Trunk,
                mass_kg: 20.0,
                local_anchor: Vec3::new(0.0, 0.42, -1.45),
                hinge_axis: -Vec3::X,
                max_swing_rad: 1.15,
                swing_angle_rad: 0.0,
                swing_angular_vel: 0.0,
                latch_health: 1.0,
                hinge_health: 1.0,
                latch_energy_j: 8_500.0,
                hinge_energy_j: 24_000.0,
                crush_zone_index: 5,
                state: PartLatchState::Latched,
            },
            DetachablePart {
                kind: VehiclePartKind::FrontLeftDoor,
                mass_kg: 32.0,
                local_anchor: Vec3::new(-0.92, 0.15, 0.45),
                hinge_axis: Vec3::Y,
                max_swing_rad: 1.25,
                swing_angle_rad: 0.0,
                swing_angular_vel: 0.0,
                latch_health: 1.0,
                hinge_health: 1.0,
                latch_energy_j: 7_500.0,
                hinge_energy_j: 22_000.0,
                crush_zone_index: 7,
                state: PartLatchState::Latched,
            },
            DetachablePart {
                kind: VehiclePartKind::FrontRightDoor,
                mass_kg: 32.0,
                local_anchor: Vec3::new(0.92, 0.15, 0.45),
                hinge_axis: -Vec3::Y,
                max_swing_rad: 1.25,
                swing_angle_rad: 0.0,
                swing_angular_vel: 0.0,
                latch_health: 1.0,
                hinge_health: 1.0,
                latch_energy_j: 7_500.0,
                hinge_energy_j: 22_000.0,
                crush_zone_index: 3,
                state: PartLatchState::Latched,
            },
            DetachablePart {
                kind: VehiclePartKind::FrontBumper,
                mass_kg: 18.0,
                local_anchor: Vec3::new(0.0, -0.10, 2.15),
                hinge_axis: Vec3::X,
                max_swing_rad: 0.0,
                swing_angle_rad: 0.0,
                swing_angular_vel: 0.0,
                latch_health: 1.0,
                hinge_health: 1.0,
                latch_energy_j: 6_000.0,
                hinge_energy_j: 14_000.0,
                crush_zone_index: 1,
                state: PartLatchState::Latched,
            },
            DetachablePart {
                kind: VehiclePartKind::RearBumper,
                mass_kg: 18.0,
                local_anchor: Vec3::new(0.0, -0.10, -2.15),
                hinge_axis: Vec3::X,
                max_swing_rad: 0.0,
                swing_angle_rad: 0.0,
                swing_angular_vel: 0.0,
                latch_health: 1.0,
                hinge_health: 1.0,
                latch_energy_j: 6_000.0,
                hinge_energy_j: 14_000.0,
                crush_zone_index: 5,
                state: PartLatchState::Latched,
            },
            DetachablePart {
                kind: VehiclePartKind::WheelFL,
                mass_kg: 29.0,
                local_anchor: Vec3::new(-0.88, -0.35, 1.40),
                hinge_axis: Vec3::X,
                max_swing_rad: 0.0,
                swing_angle_rad: 0.0,
                swing_angular_vel: 0.0,
                latch_health: 1.0,
                hinge_health: 1.0,
                latch_energy_j: 18_000.0,
                hinge_energy_j: 28_000.0,
                crush_zone_index: 0,
                state: PartLatchState::Latched,
            },
            DetachablePart {
                kind: VehiclePartKind::WheelFR,
                mass_kg: 29.0,
                local_anchor: Vec3::new(0.88, -0.35, 1.40),
                hinge_axis: Vec3::X,
                max_swing_rad: 0.0,
                swing_angle_rad: 0.0,
                swing_angular_vel: 0.0,
                latch_health: 1.0,
                hinge_health: 1.0,
                latch_energy_j: 18_000.0,
                hinge_energy_j: 28_000.0,
                crush_zone_index: 2,
                state: PartLatchState::Latched,
            },
            DetachablePart {
                kind: VehiclePartKind::WheelRL,
                mass_kg: 29.0,
                local_anchor: Vec3::new(-0.88, -0.35, -1.40),
                hinge_axis: Vec3::X,
                max_swing_rad: 0.0,
                swing_angle_rad: 0.0,
                swing_angular_vel: 0.0,
                latch_health: 1.0,
                hinge_health: 1.0,
                latch_energy_j: 18_000.0,
                hinge_energy_j: 28_000.0,
                crush_zone_index: 6,
                state: PartLatchState::Latched,
            },
            DetachablePart {
                kind: VehiclePartKind::WheelRR,
                mass_kg: 29.0,
                local_anchor: Vec3::new(0.88, -0.35, -1.40),
                hinge_axis: Vec3::X,
                max_swing_rad: 0.0,
                swing_angle_rad: 0.0,
                swing_angular_vel: 0.0,
                latch_health: 1.0,
                hinge_health: 1.0,
                latch_energy_j: 18_000.0,
                hinge_energy_j: 28_000.0,
                crush_zone_index: 4,
                state: PartLatchState::Latched,
            },
        ];

        let parts_mass: f64 = parts.iter().map(|p| f64::from(p.mass_kg)).sum();
        let initial_mass_kg = f64::from(chassis_mass_kg) + parts_mass;

        Self {
            position,
            velocity,
            angular_velocity: Vec3::ZERO,
            chassis_mass_kg,
            crush_zones,
            parts,
            detached_debris: Vec::new(),
            events: Vec::new(),
            gravity: 9.81,
            ground_y: 0.0,
            initial_mass_kg,
            tick: 0,
        }
    }

    /// Map a vehicle-local hit point (`+Z` forward, `+X` right) to one of the 8 perimeter
    /// crush zones (`0..8`).
    #[must_use]
    pub fn classify_crush_zone(local_hit_point: Vec3) -> usize {
        let x = local_hit_point.x;
        let z = local_hit_point.z;
        if z > 0.75 {
            if x < -0.45 {
                0 // FrontLeft
            } else if x > 0.45 {
                2 // FrontRight
            } else {
                1 // FrontCenter
            }
        } else if z < -0.75 {
            if x < -0.45 {
                6 // RearLeft
            } else if x > 0.45 {
                4 // RearRight
            } else {
                5 // RearCenter
            }
        } else if x >= 0.0 {
            3 // SideRight
        } else {
            7 // SideLeft
        }
    }

    /// Look up a detachable part by [`VehiclePartKind`].
    #[must_use]
    pub fn part(&self, kind: VehiclePartKind) -> Option<&DetachablePart> {
        self.parts.iter().find(|p| p.kind == kind)
    }

    /// Initial conserved total mass (`kg`) of chassis plus all 10 attached parts.
    #[must_use]
    pub const fn initial_mass_kg(&self) -> f64 {
        self.initial_mass_kg
    }

    /// Current attached vehicle mass (`kg`) (chassis + still-attached parts).
    #[must_use]
    pub fn attached_mass_kg(&self) -> f64 {
        let attached_parts: f64 = self
            .parts
            .iter()
            .filter(|p| p.state != PartLatchState::Detached)
            .map(|p| f64::from(p.mass_kg))
            .sum();
        f64::from(self.chassis_mass_kg) + attached_parts
    }

    /// Total mass (`kg`) across attached vehicle and detached part debris.
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        let debris_mass: f64 = self
            .detached_debris
            .iter()
            .map(|d| f64::from(d.mass_kg))
            .sum();
        self.attached_mass_kg() + debris_mass
    }

    /// Count of road wheels still attached to the chassis (`0..=4`).
    #[must_use]
    pub fn attached_wheel_count(&self) -> usize {
        self.parts
            .iter()
            .filter(|p| p.kind.is_wheel() && p.state != PartLatchState::Detached)
            .count()
    }

    /// Normalized drive stability in `[0.0, 1.0]`, degrading sharply on wheel detachment
    /// and moderately with corner/front suspension crush.
    #[must_use]
    pub fn drive_stability(&self) -> f32 {
        let wheels = self.attached_wheel_count();
        let wheel_factor = match wheels {
            4 => 1.0_f32,
            3 => 0.62_f32,
            2 => 0.28_f32,
            1 => 0.10_f32,
            _ => 0.0_f32,
        };
        if wheel_factor <= 0.0 {
            return 0.0;
        }
        // Corner crush zones (0, 2, 4, 6) slightly degrade suspension alignment.
        let corner_crush = (self.crush_zones[0].crush_ratio()
            + self.crush_zones[2].crush_ratio()
            + self.crush_zones[4].crush_ratio()
            + self.crush_zones[6].crush_ratio())
            * 0.25;
        (wheel_factor * (1.0 - 0.18 * corner_crush)).clamp(0.0, 1.0)
    }

    /// Apply a collision impact at `local_hit_point` with world-space `world_impulse` (`N*s`)
    /// and kinetic `impact_energy_j` (Joules).
    ///
    /// - Monotonically deforms the primary perimeter crush zone (and 25% spillover to neighbors),
    ///   clamped to each zone's `max_dent_m` chassis stop.
    /// - Damages latch and hinge health of coupled parts; swings hinged panels open on latch
    ///   failure and detaches parts into free rigid-body debris with inherited vehicle velocity
    ///   plus impact impulse on full hinge shear.
    pub fn apply_impact(
        &mut self,
        local_hit_point: Vec3,
        world_impulse: Vec3,
        impact_energy_j: f32,
    ) {
        if impact_energy_j <= 0.0 && world_impulse.length_squared() <= 0.0 {
            return;
        }
        let energy = impact_energy_j.max(0.0);
        let impulse_mag = world_impulse.length();
        let primary_zone = Self::classify_crush_zone(local_hit_point);
        let left_neighbor =
            (primary_zone + PERIMETER_CRUSH_ZONE_COUNT - 1) % PERIMETER_CRUSH_ZONE_COUNT;
        let right_neighbor = (primary_zone + 1) % PERIMETER_CRUSH_ZONE_COUNT;

        // 1. Monotonic plastic deformation of primary + neighboring crush zones.
        for (zone_idx, weight) in [
            (primary_zone, 0.72_f32),
            (left_neighbor, 0.14_f32),
            (right_neighbor, 0.14_f32),
        ] {
            let zone = &mut self.crush_zones[zone_idx];
            let zone_energy = energy * weight;
            let delta_dent = zone_energy / zone.energy_per_meter_j.max(1.0);
            let prev_dent = zone.dent_depth_m;
            zone.dent_depth_m = (zone.dent_depth_m + delta_dent).clamp(prev_dent, zone.max_dent_m);
            zone.absorbed_energy_j += zone_energy;
            if zone.dent_depth_m > prev_dent {
                self.events.push(VehicleCrushEvent {
                    tick: self.tick,
                    kind: VehicleCrushEventKind::ZoneCrushed,
                    zone_index: Some(zone_idx),
                    part: None,
                    impulse_ns: impulse_mag * weight,
                });
            }
        }

        // 2. Apply latch & hinge shear loads to parts coupled to primary/adjacent zones.
        let inherited_vel = self.velocity;
        let chassis_pos = self.position;

        for part in &mut self.parts {
            if part.state == PartLatchState::Detached {
                continue;
            }
            let coupling = if part.crush_zone_index == primary_zone {
                1.0_f32
            } else if part.crush_zone_index == left_neighbor
                || part.crush_zone_index == right_neighbor
            {
                0.22_f32
            } else {
                0.0_f32
            };
            if coupling <= 0.0 {
                continue;
            }

            let part_energy = energy * coupling;
            let latch_dmg = (part_energy / part.latch_energy_j.max(1.0)).clamp(0.0, 1.0);
            let hinge_dmg = (part_energy / part.hinge_energy_j.max(1.0)).clamp(0.0, 1.0);

            part.latch_health = (part.latch_health - latch_dmg).max(0.0);
            part.hinge_health = (part.hinge_health - hinge_dmg).max(0.0);

            if part.hinge_health <= 0.0 {
                // Full hinge shear: detach into free rigid-body debris with inherited velocity
                // plus impact impulse contribution.
                part.state = PartLatchState::Detached;
                let shear_impulse = world_impulse * (0.35 * coupling);
                let pop_dir = part.local_anchor.normalize_or_zero() + Vec3::new(0.0, 0.35, 0.0);
                let impulse_vel = if part.mass_kg > 0.0 {
                    shear_impulse / part.mass_kg
                } else {
                    Vec3::ZERO
                };
                let debris_vel = inherited_vel + impulse_vel + pop_dir * (1.2 * coupling);
                let ang_vel = part
                    .local_anchor
                    .cross(world_impulse)
                    .clamp_length_max(12.0)
                    * 0.02;

                self.detached_debris.push(DetachedPartDebris {
                    kind: part.kind,
                    mass_kg: part.mass_kg,
                    position: chassis_pos + part.local_anchor,
                    velocity: debris_vel,
                    angular_velocity: ang_vel,
                    resting: false,
                });

                self.events.push(VehicleCrushEvent {
                    tick: self.tick,
                    kind: VehicleCrushEventKind::PartDetached,
                    zone_index: Some(part.crush_zone_index),
                    part: Some(part.kind),
                    impulse_ns: impulse_mag * coupling,
                });
            } else if part.latch_health <= 0.0
                && part.state == PartLatchState::Latched
                && part.kind.is_hinged_panel()
            {
                // Partial latch failure: panel pops unlatched and swings open.
                part.state = PartLatchState::UnlatchedSwinging;
                part.swing_angular_vel = (2.8 + (impulse_mag * 0.0005)).min(8.0);
                self.events.push(VehicleCrushEvent {
                    tick: self.tick,
                    kind: VehicleCrushEventKind::PartLatchFailed,
                    zone_index: Some(part.crush_zone_index),
                    part: Some(part.kind),
                    impulse_ns: impulse_mag * coupling,
                });
            }
        }

        // 3. Apply linear and rotational chassis response.
        let mass = self.attached_mass_kg() as f32;
        if mass > 0.0 {
            self.velocity += world_impulse / mass;
            self.angular_velocity += local_hit_point.cross(world_impulse) / (mass * 2.5);
        }
    }

    /// Advance the vehicle, swinging unlatched hinged panels, and detached debris by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        let dt = dt.max(0.0);
        self.tick += 1;
        if dt <= 0.0 {
            return;
        }

        // 1. Advance chassis kinematics.
        self.position += self.velocity * dt;
        self.angular_velocity *= (1.0 - 1.5 * dt).clamp(0.0, 1.0);

        // 2. Integrate swinging unlatched hinged panels (doors, hood, trunk).
        let forward_speed = self.velocity.z.abs();
        for part in &mut self.parts {
            if part.state != PartLatchState::UnlatchedSwinging {
                continue;
            }
            // Aerodynamic airflow pushes unlatched hood/doors further open at speed.
            let aero_torque = 0.45 + 0.08 * forward_speed;
            let damping = -1.6 * part.swing_angular_vel;
            part.swing_angular_vel += (aero_torque + damping) * dt;
            part.swing_angle_rad += part.swing_angular_vel * dt;

            if part.swing_angle_rad >= part.max_swing_rad {
                part.swing_angle_rad = part.max_swing_rad;
                if part.swing_angular_vel > 0.0 {
                    part.swing_angular_vel = -part.swing_angular_vel * 0.25;
                }
            } else if part.swing_angle_rad < 0.0 {
                part.swing_angle_rad = 0.0;
                if part.swing_angular_vel < 0.0 {
                    part.swing_angular_vel = -part.swing_angular_vel * 0.25;
                }
            }
        }

        // 3. Integrate detached rigid-body part debris.
        for debris in &mut self.detached_debris {
            if debris.resting {
                continue;
            }
            debris.velocity.y -= self.gravity * dt;
            debris.position += debris.velocity * dt;

            let min_y = self.ground_y + 0.15;
            if debris.position.y <= min_y && debris.velocity.y < 0.0 {
                debris.position.y = min_y;
                debris.velocity.y = -debris.velocity.y * 0.28;
                debris.velocity.x *= 0.78;
                debris.velocity.z *= 0.78;
                debris.angular_velocity *= 0.75;
                if debris.velocity.length() < 0.2 {
                    debris.velocity = Vec3::ZERO;
                    debris.angular_velocity = Vec3::ZERO;
                    debris.resting = true;
                }
            }
        }
    }

    /// Canonical FNV-1a 64-bit state digest for deterministic verification.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut hasher = Fnv1a64::new();
        hasher.update_u64(self.tick);
        hasher.update_vec3(self.position);
        hasher.update_vec3(self.velocity);
        hasher.update_vec3(self.angular_velocity);
        hasher.update_f32(self.chassis_mass_kg);
        hasher.update_f64(self.initial_mass_kg);
        for z in &self.crush_zones {
            hasher.update_u32(z.index as u32);
            hasher.update_f32(z.dent_depth_m);
            hasher.update_f32(z.absorbed_energy_j);
        }
        hasher.update_u32(self.parts.len() as u32);
        for p in &self.parts {
            hasher.update_u8(p.kind.discriminant());
            hasher.update_u8(p.state.discriminant());
            hasher.update_f32(p.latch_health);
            hasher.update_f32(p.hinge_health);
            hasher.update_f32(p.swing_angle_rad);
            hasher.update_f32(p.swing_angular_vel);
        }
        hasher.update_u32(self.detached_debris.len() as u32);
        for d in &self.detached_debris {
            hasher.update_u8(d.kind.discriminant());
            hasher.update_f32(d.mass_kg);
            hasher.update_vec3(d.position);
            hasher.update_vec3(d.velocity);
            hasher.update_vec3(d.angular_velocity);
            hasher.update_bool(d.resting);
        }
        hasher.update_u32(self.events.len() as u32);
        for e in &self.events {
            hasher.update_u64(e.tick);
            hasher.update_u8(e.kind.discriminant());
            hasher.update_u32(e.zone_index.map_or(u32::MAX, |i| i as u32));
            hasher.update_u8(e.part.map_or(u8::MAX, VehiclePartKind::discriminant));
            hasher.update_f32(e.impulse_ns);
        }
        hasher.finish()
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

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
                *hinge_angle_rad =
                    (*hinge_angle_rad + *hinge_angular_vel * dt_seconds).clamp(0.0, 1.35);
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
                if coupled_zone == hit_zone || hit_zone.adjacent_zones().contains(&coupled_zone) {
                    let proximity = if coupled_zone == hit_zone { 1.0 } else { 0.45 };
                    hit_weight += w * proximity;
                }
            }
            if hit_weight <= 0.0 {
                continue;
            }

            let energy_loss = (plastic_energy_j / shear_scale) * hit_weight;
            let crush_floor = (1.0 - max_zone_crush * 1.15).clamp(0.0, 1.0);
            panel_state.latch_integrity = (panel_state.latch_integrity - energy_loss)
                .min(crush_floor)
                .clamp(0.0, 1.0);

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

#[cfg(test)]
mod tests {
    use super::*;

    const DT_120HZ: f32 = 1.0 / 120.0;

    fn make_three_story_building() -> BuildingCollapseSim {
        // 2x2 column grid, 3 stories above foundation.
        // Each column stack supports 3 nodes * 1,000 kg * 9.81 = 29,430 N in static equilibrium.
        // Pillar axial yield = 44,000 N (~1.5x static load), so intact columns hold safely,
        // while severing 2 ground columns doubles remaining pillar loads to ~58,860 N > 44,000 N
        // and triggers cascading collapse!
        BuildingCollapseSim::new_multi_story_grid(2, 2, 3, 4.0, 3.2, 1_000.0, 44_000.0, 35_000.0)
    }

    #[test]
    fn intact_columns_support_static_load_without_false_collapse() {
        let mut sim = make_three_story_building();
        let initial_mass = sim.initial_mass_kg();
        let initial_superstructure = sim.intact_superstructure_count();
        let initial_beams = sim.intact_beam_count();

        for _ in 0..120 {
            sim.step(DT_120HZ);
            assert_eq!(sim.total_mass_kg(), initial_mass);
        }

        assert_eq!(sim.intact_superstructure_count(), initial_superstructure);
        assert_eq!(sim.intact_beam_count(), initial_beams);
        assert!(sim.debris.is_empty());
        assert!(sim.events.is_empty());
    }

    #[test]
    fn column_destruction_cascades_upper_floor_collapse_with_exact_mass_conservation() {
        let mut sim = make_three_story_building();
        let initial_mass = sim.initial_mass_kg();
        let ground_pillars = sim.ground_pillar_ids();
        assert_eq!(ground_pillars.len(), 4);

        // Sever 2 of the 4 ground-floor columns; the remaining 2 pillars now carry double
        // vertical load (~58.9 kN > 44 kN yield), triggering cascading upper-floor collapse.
        assert!(sim.sever_beam(ground_pillars[0]));
        assert!(sim.sever_beam(ground_pillars[1]));

        for _ in 0..240 {
            sim.step(DT_120HZ);
            let intact = sim.intact_mass_kg();
            let debris = sim.debris_mass_kg();
            assert!(
                (intact + debris - initial_mass).abs() <= 1e-9,
                "mass conservation violated at tick {}: intact={} debris={} initial={}",
                sim.tick,
                intact,
                debris,
                initial_mass
            );
        }

        // All 12 superstructure nodes (3 stories * 4 columns) should have collapsed into debris.
        assert_eq!(sim.intact_superstructure_count(), 0);
        assert_eq!(sim.debris.len(), 12);
        assert!(
            sim.events
                .iter()
                .any(|e| e.kind == CollapseEventKind::BeamYielded),
            "expected cascading BeamYielded events"
        );
        assert!(
            sim.events
                .iter()
                .any(|e| e.kind == CollapseEventKind::NodeCollapsed),
            "expected NodeCollapsed events"
        );
        assert!(
            sim.events
                .iter()
                .any(|e| e.kind == CollapseEventKind::DebrisGroundImpact && e.impulse_ns > 0.0),
            "expected DebrisGroundImpact collision impulse events"
        );
    }

    #[test]
    fn vehicle_impacts_monotonically_deform_crush_zones_and_clamp_to_chassis() {
        let mut car = VehicleCrushBody::new_sedan(Vec3::new(0.0, 0.7, 0.0), Vec3::ZERO);
        let front_hit = Vec3::new(0.0, 0.0, 2.0);
        let side_hit = Vec3::new(-0.9, 0.1, 0.0);

        let mut prev_front = 0.0_f32;
        let mut prev_side = 0.0_f32;

        for _ in 0..10 {
            car.apply_impact(front_hit, Vec3::new(0.0, 0.0, -3_000.0), 8_000.0);
            car.apply_impact(side_hit, Vec3::new(2_500.0, 0.0, 0.0), 6_000.0);
            car.step(DT_120HZ);

            let front_dent = car.crush_zones[1].dent_depth_m;
            let side_dent = car.crush_zones[7].dent_depth_m;

            assert!(front_dent >= prev_front, "front dent must be monotonic");
            assert!(side_dent >= prev_side, "side dent must be monotonic");
            assert!(
                front_dent <= car.crush_zones[1].max_dent_m,
                "front dent must clamp to chassis frame"
            );
            assert!(
                side_dent <= car.crush_zones[7].max_dent_m,
                "side dent must clamp to chassis frame"
            );

            prev_front = front_dent;
            prev_side = side_dent;
        }

        // After 10 heavy impacts, both zones should have reached their chassis frame stop.
        assert_eq!(
            car.crush_zones[1].dent_depth_m,
            car.crush_zones[1].max_dent_m
        );
        assert_eq!(
            car.crush_zones[7].dent_depth_m,
            car.crush_zones[7].max_dent_m
        );
    }

    #[test]
    fn vehicle_latch_failure_opens_door_before_full_shear_detaches_with_inherited_momentum() {
        let initial_vel = Vec3::new(0.0, 0.0, 18.0);
        let mut car = VehicleCrushBody::new_sedan(Vec3::new(0.0, 0.7, 0.0), initial_vel);
        let door_hit = Vec3::new(-0.92, 0.15, 0.1);

        // Impact 1: enough to break FrontLeftDoor latch (7,500 J) but not full hinge shear (22,000 J).
        car.apply_impact(door_hit, Vec3::new(4_000.0, 0.0, 0.0), 10_000.0);
        let door = car
            .part(VehiclePartKind::FrontLeftDoor)
            .expect("door exists");
        assert_eq!(door.state, PartLatchState::UnlatchedSwinging);
        assert!(door.hinge_health > 0.0);
        assert!(car.detached_debris.is_empty());

        // Step forward: aerodynamic airflow + opening angular velocity swings the door open.
        for _ in 0..30 {
            car.step(DT_120HZ);
        }
        let swung_angle = car
            .part(VehiclePartKind::FrontLeftDoor)
            .expect("door exists")
            .swing_angle_rad;
        assert!(
            swung_angle > 0.25,
            "unlatched door should swing open, got {swung_angle} rad"
        );

        // Record vehicle velocity right before full shear.
        let pre_shear_vel = car.velocity;

        // Impact 2: heavy side impact shears the remaining door hinges completely.
        let shear_impulse = Vec3::new(9_000.0, 1_200.0, 0.0);
        car.apply_impact(door_hit, shear_impulse, 18_000.0);

        let door_after = car
            .part(VehiclePartKind::FrontLeftDoor)
            .expect("door exists");
        assert_eq!(door_after.state, PartLatchState::Detached);

        let debris = car
            .detached_debris
            .iter()
            .find(|d| d.kind == VehiclePartKind::FrontLeftDoor)
            .expect("detached door debris must be spawned");

        // Detached door inherits forward vehicle momentum (+Z) plus lateral impact impulse (+X).
        assert!(
            debris.velocity.z > pre_shear_vel.z * 0.85,
            "detached door must inherit vehicle forward velocity: debris.z={} vs car.z={}",
            debris.velocity.z,
            pre_shear_vel.z
        );
        assert!(
            debris.velocity.x > pre_shear_vel.x + 10.0,
            "detached door must receive impact impulse velocity"
        );
        assert!((car.total_mass_kg() - car.initial_mass_kg()).abs() <= 1e-9);
    }

    #[test]
    fn wheel_detachment_degrades_drive_stability() {
        let mut car =
            VehicleCrushBody::new_sedan(Vec3::new(0.0, 0.7, 0.0), Vec3::new(0.0, 0.0, 12.0));
        let stability_4 = car.drive_stability();
        assert_eq!(car.attached_wheel_count(), 4);
        assert!((stability_4 - 1.0).abs() < 1e-6);

        // High-energy Front-Left corner impact shears WheelFL.
        car.apply_impact(
            Vec3::new(-0.88, -0.35, 1.40),
            Vec3::new(6_000.0, 800.0, -5_000.0),
            35_000.0,
        );
        assert_eq!(car.attached_wheel_count(), 3);
        let stability_3 = car.drive_stability();
        assert!(
            stability_3 < stability_4 - 0.3,
            "losing 1 wheel must significantly degrade drive stability: {stability_3} vs {stability_4}"
        );

        // High-energy Rear-Right corner impact shears WheelRR.
        car.apply_impact(
            Vec3::new(0.88, -0.35, -1.40),
            Vec3::new(-6_000.0, 800.0, 5_000.0),
            35_000.0,
        );
        assert_eq!(car.attached_wheel_count(), 2);
        let stability_2 = car.drive_stability();
        assert!(
            stability_2 < stability_3 - 0.25,
            "losing 2nd wheel must further degrade drive stability: {stability_2} vs {stability_3}"
        );
        assert!((car.total_mass_kg() - car.initial_mass_kg()).abs() <= 1e-9);
    }

    #[test]
    fn front_impact_detaches_bumper_and_pops_hood_latch() {
        let mut car =
            VehicleCrushBody::new_sedan(Vec3::new(0.0, 0.7, 0.0), Vec3::new(0.0, 0.0, 15.0));
        // 16 kJ front-center impact: shears FrontBumper (14 kJ hinge) and unlatches Hood (9 kJ latch < 16 kJ < 26 kJ hinge).
        car.apply_impact(
            Vec3::new(0.0, 0.0, 2.1),
            Vec3::new(0.0, 500.0, -8_000.0),
            16_000.0,
        );
        for _ in 0..40 {
            car.step(DT_120HZ);
        }

        assert_eq!(
            car.part(VehiclePartKind::FrontBumper)
                .expect("bumper")
                .state,
            PartLatchState::Detached
        );
        let hood = car.part(VehiclePartKind::Hood).expect("hood");
        assert_eq!(hood.state, PartLatchState::UnlatchedSwinging);
        assert!(hood.swing_angle_rad > 0.2);
        assert!((car.total_mass_kg() - car.initial_mass_kg()).abs() <= 1e-9);
    }

    #[test]
    fn determinism_120hz_bit_exact() {
        let run_scenario = || -> (u64, u64) {
            let mut bld = make_three_story_building();
            let pillars = bld.ground_pillar_ids();
            bld.sever_beam(pillars[0]);
            bld.sever_beam(pillars[3]);

            let mut car =
                VehicleCrushBody::new_sedan(Vec3::new(2.0, 0.7, -5.0), Vec3::new(0.0, 0.0, 16.0));

            for tick in 0..240_u32 {
                if tick == 10 {
                    car.apply_impact(
                        Vec3::new(-0.92, 0.15, 0.2),
                        Vec3::new(4_200.0, 200.0, -500.0),
                        10_500.0,
                    );
                }
                if tick == 45 {
                    car.apply_impact(
                        Vec3::new(-0.92, 0.15, 0.2),
                        Vec3::new(8_500.0, 900.0, -1_200.0),
                        20_000.0,
                    );
                    bld.apply_blast(Vec3::new(2.0, 3.2, 2.0), 5.0, 40_000.0);
                }
                if tick == 90 {
                    car.apply_impact(
                        Vec3::new(0.88, -0.35, 1.4),
                        Vec3::new(-7_000.0, 600.0, -4_000.0),
                        34_000.0,
                    );
                }
                bld.step(DT_120HZ);
                car.step(DT_120HZ);
            }

            (bld.state_digest(), car.state_digest())
        };

        let (bld_digest_a, car_digest_a) = run_scenario();
        let (bld_digest_b, car_digest_b) = run_scenario();
        assert_eq!(bld_digest_a, bld_digest_b);
        assert_eq!(car_digest_a, car_digest_b);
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
    fn non_contiguous_ids_dangling_beams_and_duplicate_id_last_writer_wins() {
        let mut sim = BuildingCollapseSim::new();
        let make_node = |id, floor, y, kind| {
            StructuralNode::new(id, floor, Vec3::new(0.0, y, 0.0), Vec3::splat(0.5), 1_000.0, kind)
        };
        sim.add_node(make_node(100, 0, 0.0, StructuralNodeKind::Foundation));
        sim.add_node(make_node(500, 1, 3.0, StructuralNodeKind::Slab));
        // Duplicate ID 900: second entry (floor 2, y=6) wins as in BTreeMap::from_iter.
        sim.add_node(make_node(900, 1, 3.5, StructuralNodeKind::Slab));
        sim.add_node(make_node(900, 2, 6.0, StructuralNodeKind::Roof));
        sim.add_node(make_node(777, 1, 3.0, StructuralNodeKind::Slab)); // unsupported island

        // Pillar connecting 100 -> 500, girder 500 -> 900 (higher floor), plus dangling + self-loop.
        sim.add_beam(StructuralBeam::new(
            1,
            100,
            500,
            StructuralBeamKind::Pillar,
            50_000.0,
            25_000.0,
        ));
        sim.add_beam(StructuralBeam::new(
            2,
            500,
            900,
            StructuralBeamKind::Pillar,
            50_000.0,
            25_000.0,
        ));
        sim.add_beam(StructuralBeam::new(
            3,
            500,
            999_999,
            StructuralBeamKind::Girder,
            50_000.0,
            25_000.0,
        ));
        sim.add_beam(StructuralBeam::new(
            4,
            500,
            500,
            StructuralBeamKind::Girder,
            50_000.0,
            25_000.0,
        ));

        assert_eq!(sim.ground_pillar_ids(), vec![1]);
        sim.step(DT_120HZ);
        // Node 777 is disconnected from foundation and collapses immediately.
        assert_eq!(sim.debris.len(), 1);
        assert_eq!(sim.debris[0].source_node_id, 777);
        assert!((sim.total_mass_kg() - sim.initial_mass_kg()).abs() <= 1e-9);
    }

    #[test]
    fn duplicate_id_nodes_propagate_full_combined_load() {
        let make_sim = |pillar_yield_n: f32| {
            let mut sim = BuildingCollapseSim::new();
            let make_node = |id, floor, y, kind| {
                StructuralNode::new(
                    id,
                    floor,
                    Vec3::new(0.0, y, 0.0),
                    Vec3::splat(0.5),
                    1_000.0,
                    kind,
                )
            };
            sim.add_node(make_node(1, 0, 0.0, StructuralNodeKind::Foundation));
            sim.add_node(make_node(2, 1, 3.0, StructuralNodeKind::Slab));
            sim.add_node(make_node(2, 1, 3.0, StructuralNodeKind::Slab));
            sim.add_beam(StructuralBeam::new(
                1,
                1,
                2,
                StructuralBeamKind::Pillar,
                pillar_yield_n,
                pillar_yield_n * 0.5,
            ));
            sim
        };

        // 1. Sub-yield check: exact combined load from both duplicate-ID slabs (2 * 1000 * 9.81 = 19,620 N).
        let mut strong = make_sim(25_000.0);
        strong.step(DT_120HZ);
        assert!(strong.beams[0].intact);
        assert!(
            (strong.beams[0].current_axial_n - 19_620.0).abs() < 1e-1,
            "expected 19,620 N combined axial load from duplicate-ID slabs, got {}",
            strong.beams[0].current_axial_n
        );
        assert!(strong.debris.is_empty());

        // 2. Yield check: 15 kN pillar yields under 19.62 kN and both duplicate-ID slabs collapse.
        let mut weak = make_sim(15_000.0);
        let initial_mass = weak.initial_mass_kg();
        weak.step(DT_120HZ);
        assert!(!weak.beams[0].intact);
        assert_eq!(weak.debris.len(), 2);
        assert!((weak.total_mass_kg() - initial_mass).abs() <= 1e-9);
    }

    #[test]
    fn large_multi_story_blast_cascade_conserves_mass() {
        let mut sim =
            BuildingCollapseSim::new_multi_story_grid(4, 4, 6, 4.0, 3.5, 1_000.0, 70_000.0, 45_000.0);
        let initial_mass = sim.initial_mass_kg();
        let pillars = sim.ground_pillar_ids();
        assert_eq!(pillars.len(), 16);
        for &id in &pillars[..8] {
            assert!(sim.sever_beam(id));
        }
        for _ in 0..180 {
            sim.step(DT_120HZ);
            assert!((sim.total_mass_kg() - initial_mass).abs() <= 1e-9);
        }
        assert!(sim.debris.len() >= 8);
        assert!(
            sim.events
                .iter()
                .any(|e| e.kind == CollapseEventKind::BeamYielded)
        );
        assert!(
            sim.events
                .iter()
                .any(|e| e.kind == CollapseEventKind::NodeCollapsed)
        );
    }
}
