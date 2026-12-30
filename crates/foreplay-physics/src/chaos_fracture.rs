//! Structural Stress-Graph & Real-Time Voronoi Fracture (`chaos_fracture`).
//!
//! Foreplay's leaner, deterministic, zero-GC alternative to UE5 Chaos Destruction (`MPL-2.0`).
//! Models load-bearing structures as an undirected adjacency graph of [`StructuralPiece`]s,
//! resolves distance-attenuated blast damage, propagates ground-anchor connectivity (`O(V + E)`
//! BFS) and top-down vertical gravity loads, and deterministically fractures destroyed or
//! collapsed pieces into mass-conserving Voronoi [`FractureDebrisChunk`]s.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::Instant;

use bevy_math::Vec3;
use foreplay_core::destruction_support::{SupportError, SupportHierarchyDesc};

/// Structural material presets governing load capacity, shear resistance, and blast attenuation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StructuralMaterial {
    Wood,
    Stone,
    ReinforcedConcrete,
    Steel,
}

impl StructuralMaterial {
    /// Maximum vertical load (in kilograms) a single intact piece of this material can support.
    #[must_use]
    pub const fn max_load_kg(&self) -> f32 {
        match self {
            Self::Wood => 1_500.0,
            Self::Stone => 6_000.0,
            Self::ReinforcedConcrete => 18_000.0,
            Self::Steel => 45_000.0,
        }
    }

    /// Shear strength threshold (in kN-equivalent impulse units) resisting fracture damage.
    #[must_use]
    pub const fn shear_strength(&self) -> f32 {
        match self {
            Self::Wood => 80.0,
            Self::Stone => 180.0,
            Self::ReinforcedConcrete => 450.0,
            Self::Steel => 950.0,
        }
    }

    /// Fractional blast energy absorption in `[0.0, 1.0)`.
    #[must_use]
    pub const fn blast_resistance(&self) -> f32 {
        match self {
            Self::Wood => 0.20,
            Self::Stone => 0.45,
            Self::ReinforcedConcrete => 0.70,
            Self::Steel => 0.88,
        }
    }
}

/// A single load-bearing structural element (pillar, beam, wall, or slab) in the stress graph.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct StructuralPiece {
    pub id: u32,
    pub position: Vec3,
    pub half_extents: Vec3,
    pub mass_kg: f32,
    pub material: StructuralMaterial,
    pub is_ground_anchored: bool,
    pub integrity: f32,
    pub intact: bool,
}

impl StructuralPiece {
    /// Construct a new intact structural piece with full integrity (`1.0`).
    #[must_use]
    pub const fn new(
        id: u32,
        position: Vec3,
        half_extents: Vec3,
        mass_kg: f32,
        material: StructuralMaterial,
        is_ground_anchored: bool,
    ) -> Self {
        Self {
            id,
            position,
            half_extents,
            mass_kg,
            material,
            is_ground_anchored,
            integrity: 1.0,
            intact: true,
        }
    }

    /// Shortest Euclidean distance from `point` to this piece's axis-aligned bounding box.
    #[must_use]
    fn distance_to_point(&self, point: Vec3) -> f32 {
        let min = self.position - self.half_extents;
        let max = self.position + self.half_extents;
        let clamped = point.clamp(min, max);
        (point - clamped).length()
    }
}

/// A deterministic Voronoi debris chunk spawned from a destroyed or collapsed [`StructuralPiece`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FractureDebrisChunk {
    pub source_piece_id: u32,
    pub chunk_index: u8,
    pub position: Vec3,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub half_extents: Vec3,
    pub mass_kg: f32,
}

/// Summary telemetry returned from a single [`StructuralStressGraph::apply_explosion`] solve.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CollapseReceipt {
    pub pieces_destroyed_by_blast: usize,
    pub pieces_collapsed_by_gravity: usize,
    pub debris_chunks_spawned: usize,
    pub surviving_pieces: usize,
    pub elapsed_us: u64,
}

/// Deterministic structural connectivity and load-bearing stress graph.
///
/// Stores pieces in a contiguous flat `Vec` with index-based adjacency lists and a `BTreeMap`
/// ID index so every BFS, load propagation pass, and Voronoi fracture is 100% deterministic
/// across platforms and runs in sub-millisecond time.
#[derive(Clone, Debug, Default)]
pub struct StructuralStressGraph {
    pieces: Vec<StructuralPiece>,
    adjacency: Vec<Vec<usize>>,
    id_to_index: BTreeMap<u32, usize>,
}

impl StructuralStressGraph {
    /// Create an empty structural stress graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a structural piece into the graph (or replace an existing piece with the same `id`).
    pub fn add_piece(&mut self, piece: StructuralPiece) {
        if let Some(&idx) = self.id_to_index.get(&piece.id) {
            self.pieces[idx] = piece;
        } else {
            let idx = self.pieces.len();
            self.pieces.push(piece);
            self.adjacency.push(Vec::new());
            self.id_to_index.insert(piece.id, idx);
        }
    }

    /// Connect two structural pieces with a bidirectional load-bearing bond.
    ///
    /// Returns `true` if both piece IDs exist and `a != b`.
    pub fn connect(&mut self, a: u32, b: u32) -> bool {
        if a == b {
            return false;
        }
        let (Some(&idx_a), Some(&idx_b)) = (self.id_to_index.get(&a), self.id_to_index.get(&b))
        else {
            return false;
        };

        if !self.adjacency[idx_a].contains(&idx_b) {
            self.adjacency[idx_a].push(idx_b);
        }
        if !self.adjacency[idx_b].contains(&idx_a) {
            self.adjacency[idx_b].push(idx_a);
        }
        true
    }

    /// Look up a piece by its ID.
    #[must_use]
    pub fn piece(&self, id: u32) -> Option<&StructuralPiece> {
        self.id_to_index.get(&id).map(|&idx| &self.pieces[idx])
    }

    /// Read-only slice of all pieces registered in the graph.
    #[must_use]
    pub fn pieces(&self) -> &[StructuralPiece] {
        &self.pieces
    }

    /// Count of currently intact structural pieces.
    #[must_use]
    pub fn intact_count(&self) -> usize {
        self.pieces.iter().filter(|p| p.intact).count()
    }

    /// Detonate an explosion at `center`, damaging pieces within `radius`, collapsing any
    /// unsupported floating islands or overloaded supports, and fracturing all newly failed
    /// pieces into `chunks_per_piece` deterministic Voronoi [`FractureDebrisChunk`]s.
    pub fn apply_explosion(
        &mut self,
        center: Vec3,
        radius: f32,
        impulse: f32,
        chunks_per_piece: u8,
    ) -> (CollapseReceipt, Vec<FractureDebrisChunk>) {
        let start = Instant::now();
        let n = self.pieces.len();

        let mut destroyed_by_blast: Vec<usize> = Vec::new();
        let mut collapsed_by_gravity: Vec<usize> = Vec::new();

        // Phase 1: Distance-attenuated blast damage.
        if radius > 0.0 && impulse > 0.0 {
            for (idx, piece) in self.pieces.iter_mut().enumerate() {
                if !piece.intact {
                    continue;
                }
                let dist = piece.distance_to_point(center);
                if dist < radius {
                    let falloff = (1.0 - dist / radius).clamp(0.0, 1.0);
                    let attenuated_impulse = impulse * falloff;
                    let resistance_factor =
                        (1.0 - piece.material.blast_resistance()).clamp(0.05, 1.0);
                    let damage = (attenuated_impulse * resistance_factor)
                        / piece.material.shear_strength().max(1.0);
                    piece.integrity = (piece.integrity - damage).max(0.0);
                    if piece.integrity <= 0.0 {
                        piece.intact = false;
                        destroyed_by_blast.push(idx);
                    }
                }
            }
        }

        // Phase 2: Iterative O(V + E) ground-anchor BFS + vertical load capacity propagation.
        let mut supported = vec![false; n];
        let mut bfs_dist = vec![u32::MAX; n];
        let mut queue = VecDeque::with_capacity(n);
        let mut carried_load = vec![0.0_f32; n];
        let mut order: Vec<usize> = Vec::with_capacity(n);

        loop {
            supported.fill(false);
            bfs_dist.fill(u32::MAX);
            queue.clear();

            // Seed BFS from all intact ground-anchored pieces.
            for (idx, piece) in self.pieces.iter().enumerate() {
                if piece.intact && piece.is_ground_anchored {
                    supported[idx] = true;
                    bfs_dist[idx] = 0;
                    queue.push_back(idx);
                }
            }

            // O(V + E) connectivity flood from ground anchors.
            while let Some(u) = queue.pop_front() {
                let next_dist = bfs_dist[u].saturating_add(1);
                for &v in &self.adjacency[u] {
                    if self.pieces[v].intact && !supported[v] {
                        supported[v] = true;
                        bfs_dist[v] = next_dist;
                        queue.push_back(v);
                    }
                }
            }

            let mut any_collapsed = false;

            // Collapse floating islands (intact pieces no longer connected to ground).
            for (idx, (piece, &is_supported)) in self.pieces.iter_mut().zip(&supported).enumerate()
            {
                if piece.intact && !is_supported {
                    piece.intact = false;
                    piece.integrity = 0.0;
                    collapsed_by_gravity.push(idx);
                    any_collapsed = true;
                }
            }

            // Propagate vertical loads top-down along the BFS DAG (descending bfs_dist).
            order.clear();
            for (idx, ((piece, &is_supported), load)) in self
                .pieces
                .iter()
                .zip(&supported)
                .zip(&mut carried_load)
                .enumerate()
            {
                if piece.intact && is_supported {
                    *load = piece.mass_kg.max(0.0);
                    order.push(idx);
                } else {
                    *load = 0.0;
                }
            }

            order.sort_unstable_by(|&a, &b| {
                bfs_dist[b]
                    .cmp(&bfs_dist[a])
                    .then_with(|| {
                        self.pieces[b]
                            .position
                            .y
                            .total_cmp(&self.pieces[a].position.y)
                    })
                    .then_with(|| self.pieces[b].id.cmp(&self.pieces[a].id))
            });

            for &u in &order {
                let d_u = bfs_dist[u];
                if d_u == 0 {
                    continue;
                }
                let mut parent_count = 0usize;
                for &v in &self.adjacency[u] {
                    if self.pieces[v].intact && supported[v] && bfs_dist[v] < d_u {
                        parent_count += 1;
                    }
                }
                if parent_count > 0 {
                    let share = carried_load[u] / parent_count as f32;
                    for &v in &self.adjacency[u] {
                        if self.pieces[v].intact && supported[v] && bfs_dist[v] < d_u {
                            carried_load[v] += share;
                        }
                    }
                }
            }

            // Collapse any piece whose carried vertical load exceeds its effective capacity.
            for &idx in &order {
                let piece = &mut self.pieces[idx];
                let effective_capacity =
                    piece.material.max_load_kg() * piece.integrity.clamp(0.0, 1.0);
                if carried_load[idx] > effective_capacity {
                    piece.intact = false;
                    piece.integrity = 0.0;
                    collapsed_by_gravity.push(idx);
                    any_collapsed = true;
                }
            }

            if !any_collapsed {
                break;
            }
        }

        // Phase 3: Deterministic Voronoi fracture with conserved mass.
        let total_failed = destroyed_by_blast.len() + collapsed_by_gravity.len();
        let mut debris = Vec::with_capacity(total_failed * usize::from(chunks_per_piece));

        for &idx in &destroyed_by_blast {
            fracture_piece_voronoi(
                &self.pieces[idx],
                center,
                radius,
                impulse,
                chunks_per_piece,
                true,
                &mut debris,
            );
        }
        for &idx in &collapsed_by_gravity {
            fracture_piece_voronoi(
                &self.pieces[idx],
                center,
                radius,
                impulse,
                chunks_per_piece,
                false,
                &mut debris,
            );
        }

        let surviving_pieces = self.intact_count();
        let elapsed_us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);

        let receipt = CollapseReceipt {
            pieces_destroyed_by_blast: destroyed_by_blast.len(),
            pieces_collapsed_by_gravity: collapsed_by_gravity.len(),
            debris_chunks_spawned: debris.len(),
            surviving_pieces,
            elapsed_us,
        };

        (receipt, debris)
    }
}

/// Deterministic splitmix64 mixer for cross-platform reproducible Voronoi fracture offsets.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Map a 64-bit hash to a deterministic float in `[0.0, 1.0)`.
#[inline]
fn hash_to_unit_f32(h: u64) -> f32 {
    let bits = (h >> 40) as u32; // 24 bits of mantissa precision
    (bits as f32) / 16_777_216.0
}

/// Deterministically split `piece` into `chunks_per_piece` Voronoi-offset debris chunks with
/// exact mass conservation (`sum(chunk.mass_kg) == piece.mass_kg`).
fn fracture_piece_voronoi(
    piece: &StructuralPiece,
    blast_center: Vec3,
    blast_radius: f32,
    blast_impulse: f32,
    chunks_per_piece: u8,
    destroyed_by_blast: bool,
    out: &mut Vec<FractureDebrisChunk>,
) {
    let count = usize::from(chunks_per_piece);
    if count == 0 {
        return;
    }

    let total_mass = piece.mass_kg.max(0.0);

    // Precompute deterministic Voronoi cell weights in [0.6, 1.4] so chunks vary organically
    // while strictly conserving total piece mass.
    let mut weights = [0.0_f32; 255];
    let mut weight_sum = 0.0_f32;
    for (i, slot) in weights.iter_mut().take(count).enumerate() {
        let seed = (u64::from(piece.id) << 16) ^ (i as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        let u = hash_to_unit_f32(splitmix64(seed));
        let w = 0.6 + 0.8 * u;
        *slot = w;
        weight_sum += w;
    }

    let inv_weight_sum = if weight_sum > 0.0 {
        1.0 / weight_sum
    } else {
        1.0 / count as f32
    };

    let mut accumulated_mass = 0.0_f32;

    for (i, &w) in weights.iter().take(count).enumerate() {
        let chunk_index = i as u8;
        let mass_kg = if i + 1 == count {
            (total_mass - accumulated_mass).max(0.0)
        } else {
            let m = total_mass * (w * inv_weight_sum);
            accumulated_mass += m;
            m
        };

        let volume_fraction = if total_mass > 0.0 {
            (mass_kg / total_mass).clamp(1e-4, 1.0)
        } else {
            1.0 / count as f32
        };
        let scale = volume_fraction.cbrt();
        let chunk_half_extents = piece.half_extents * scale;

        // Deterministic Voronoi site offset within the piece's bounding box.
        let base_seed = (u64::from(piece.id) << 24) ^ ((i as u64) << 8) ^ 0xA5A5_5A5A_1234_5678;
        let rx = hash_to_unit_f32(splitmix64(base_seed ^ 1)) * 2.0 - 1.0;
        let ry = hash_to_unit_f32(splitmix64(base_seed ^ 2)) * 2.0 - 1.0;
        let rz = hash_to_unit_f32(splitmix64(base_seed ^ 3)) * 2.0 - 1.0;
        let max_offset = (piece.half_extents - chunk_half_extents).max(Vec3::ZERO);
        let local_offset = Vec3::new(rx * max_offset.x, ry * max_offset.y, rz * max_offset.z);
        let position = piece.position + local_offset;

        // Compute outward radial blast velocity + Voronoi separation + torque spin.
        let from_blast = position - blast_center;
        let dist = from_blast.length();
        let radial_dir = if dist > 1e-5 {
            from_blast / dist
        } else {
            local_offset.normalize_or_zero()
        };
        let scatter_dir = local_offset.normalize_or_zero();

        let blast_speed = if blast_radius > 0.0 && blast_impulse > 0.0 {
            let effective_radius = if destroyed_by_blast {
                blast_radius
            } else {
                blast_radius * 1.5
            };
            let falloff = (1.0 - dist / effective_radius).clamp(0.0, 1.0);
            (blast_impulse * falloff) / piece.mass_kg.max(1.0)
        } else {
            0.0
        };

        let linear_velocity = if destroyed_by_blast {
            radial_dir * blast_speed + scatter_dir * (1.5 + 0.25 * blast_speed) + Vec3::Y * 1.2
        } else {
            radial_dir * (blast_speed * 0.35) + scatter_dir * 0.8 + Vec3::new(0.0, -0.5, 0.0)
        };

        // Torque-induced angular velocity from off-center blast impulse + deterministic tumble.
        let torque_spin = local_offset.cross(radial_dir) * (blast_speed.max(1.0) * 0.6);
        let sx = hash_to_unit_f32(splitmix64(base_seed ^ 4)) * 2.0 - 1.0;
        let sy = hash_to_unit_f32(splitmix64(base_seed ^ 5)) * 2.0 - 1.0;
        let sz = hash_to_unit_f32(splitmix64(base_seed ^ 6)) * 2.0 - 1.0;
        let angular_velocity = torque_spin + Vec3::new(sx, sy, sz) * 2.5;

        out.push(FractureDebrisChunk {
            source_piece_id: piece.id,
            chunk_index,
            position,
            linear_velocity,
            angular_velocity,
            half_extents: chunk_half_extents,
            mass_kg,
        });
    }
}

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
// 3. 3D Voronoi Half-Space Convex Cell Cutter & Blast Support Stress Hierarchy
// ============================================================================

/// Watertight B-Rep convex polyhedron supporting exact half-space clipping and volume integration.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct ConvexPolyhedron {
    /// Unique vertex positions in local/world space.
    pub vertices: Vec<Vec3>,
    /// Counter-clockwise outward-wound polygon vertex loops.
    pub faces: Vec<Vec<usize>>,
    /// Neighbor Voronoi seed index that created each clipped face (`None` for exterior faces).
    pub face_neighbor_ids: Vec<Option<usize>>,
}

impl ConvexPolyhedron {
    /// Construct a closed, outward-wound axis-aligned box `[min, max]`.
    #[must_use]
    pub fn from_aabb(min: Vec3, max: Vec3) -> Self {
        let vertices = vec![
            Vec3::new(min.x, min.y, min.z), // 0
            Vec3::new(max.x, min.y, min.z), // 1
            Vec3::new(max.x, max.y, min.z), // 2
            Vec3::new(min.x, max.y, min.z), // 3
            Vec3::new(min.x, min.y, max.z), // 4
            Vec3::new(max.x, min.y, max.z), // 5
            Vec3::new(max.x, max.y, max.z), // 6
            Vec3::new(min.x, max.y, max.z), // 7
        ];
        // Every face is wound counter-clockwise when viewed from outside the box.
        let faces = vec![
            vec![0, 3, 2, 1], // -Z
            vec![4, 5, 6, 7], // +Z
            vec![0, 1, 5, 4], // -Y
            vec![3, 7, 6, 2], // +Y
            vec![0, 4, 7, 3], // -X
            vec![1, 2, 6, 5], // +X
        ];
        let face_neighbor_ids = vec![None; 6];
        Self {
            vertices,
            faces,
            face_neighbor_ids,
        }
    }

    /// True if this polyhedron has no remaining faces.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.faces.is_empty() || self.vertices.len() < 4
    }

    /// Compute exact signed volume and centroid via the Divergence Theorem over fan-triangulated faces.
    #[must_use]
    pub fn volume_and_centroid(&self) -> (f32, Vec3) {
        if self.is_empty() {
            return (0.0, Vec3::ZERO);
        }
        let inv_n = 1.0 / self.vertices.len() as f32;
        let origin = self.vertices.iter().copied().sum::<Vec3>() * inv_n;

        let mut total_vol = 0.0_f32;
        let mut weighted_centroid = Vec3::ZERO;
        for face in &self.faces {
            if face.len() < 3 {
                continue;
            }
            let a = self.vertices[face[0]] - origin;
            for k in 1..(face.len() - 1) {
                let b = self.vertices[face[k]] - origin;
                let c = self.vertices[face[k + 1]] - origin;
                let tet_vol = a.dot(b.cross(c)) / 6.0;
                let tet_centroid = origin + (a + b + c) * 0.25;
                total_vol += tet_vol;
                weighted_centroid += tet_centroid * tet_vol;
            }
        }
        if total_vol.abs() <= 1e-10 {
            return (0.0, origin);
        }
        (total_vol.abs(), weighted_centroid / total_vol)
    }

    /// Area and centroid of a face by index.
    #[must_use]
    pub fn face_area_and_centroid(&self, face_idx: usize) -> (f32, Vec3) {
        let Some(face) = self.faces.get(face_idx) else {
            return (0.0, Vec3::ZERO);
        };
        if face.len() < 3 {
            return (0.0, Vec3::ZERO);
        }
        let v0 = self.vertices[face[0]];
        let mut area_sum = 0.0_f32;
        let mut center_sum = Vec3::ZERO;
        for k in 1..(face.len() - 1) {
            let v1 = self.vertices[face[k]];
            let v2 = self.vertices[face[k + 1]];
            let tri_area = 0.5 * (v1 - v0).cross(v2 - v0).length();
            let tri_center = (v0 + v1 + v2) / 3.0;
            area_sum += tri_area;
            center_sum += tri_center * tri_area;
        }
        if area_sum <= 1e-10 {
            return (0.0, v0);
        }
        (area_sum, center_sum / area_sum)
    }

    /// Clip this convex polyhedron against the half-space `dot(p - plane_point, outward_normal) <= 0`.
    pub fn clip_half_space(
        &mut self,
        plane_point: Vec3,
        outward_normal: Vec3,
        neighbor_seed: Option<usize>,
    ) {
        const EPS: f32 = 1e-5;
        let n_len_sq = outward_normal.length_squared();
        if n_len_sq <= 1e-12 || self.is_empty() {
            return;
        }
        let n = outward_normal / n_len_sq.sqrt();
        let dists: Vec<f32> = self
            .vertices
            .iter()
            .map(|&v| n.dot(v - plane_point))
            .collect();

        if dists.iter().all(|&d| d <= EPS) {
            return;
        }
        if dists.iter().all(|&d| d >= -EPS) {
            self.vertices.clear();
            self.faces.clear();
            self.face_neighbor_ids.clear();
            return;
        }

        let mut new_vertices = self.vertices.clone();
        let mut edge_cuts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut cap_points: Vec<usize> = Vec::new();
        let mut new_faces: Vec<Vec<usize>> = Vec::with_capacity(self.faces.len() + 1);
        let mut new_neighbors: Vec<Option<usize>> = Vec::with_capacity(self.faces.len() + 1);

        for (face_idx, face) in self.faces.iter().enumerate() {
            if face.len() < 3 {
                continue;
            }
            let mut out_loop: Vec<usize> = Vec::with_capacity(face.len() + 2);
            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                let da = dists[a];
                let db = dists[b];
                if da <= EPS {
                    out_loop.push(a);
                    if da.abs() <= EPS {
                        cap_points.push(a);
                    }
                }
                if (da < -EPS && db > EPS) || (da > EPS && db < -EPS) {
                    let key = if a < b { (a, b) } else { (b, a) };
                    let cut_v = *edge_cuts.entry(key).or_insert_with(|| {
                        let t = (-da / (db - da)).clamp(0.0, 1.0);
                        let pos = new_vertices[a].lerp(new_vertices[b], t);
                        let id = new_vertices.len();
                        new_vertices.push(pos);
                        id
                    });
                    out_loop.push(cut_v);
                    cap_points.push(cut_v);
                }
            }

            out_loop.dedup();
            if out_loop.len() >= 2 && out_loop.first() == out_loop.last() {
                out_loop.pop();
            }
            let all_on_plane = out_loop
                .iter()
                .all(|&vid| vid < dists.len() && dists[vid].abs() <= EPS || vid >= dists.len());
            if out_loop.len() >= 3 && !all_on_plane {
                new_faces.push(out_loop);
                new_neighbors.push(self.face_neighbor_ids.get(face_idx).copied().flatten());
            }
        }

        // Deduplicate cap points spatially and sort CCW around cap centroid in plane (u, v).
        let mut unique_cap: Vec<usize> = Vec::new();
        for vid in cap_points {
            let p = new_vertices[vid];
            if !unique_cap
                .iter()
                .any(|&u| u == vid || (new_vertices[u] - p).length_squared() <= 1e-10)
            {
                unique_cap.push(vid);
            }
        }

        if unique_cap.len() >= 3 {
            let cap_center =
                unique_cap.iter().map(|&v| new_vertices[v]).sum::<Vec3>() / unique_cap.len() as f32;
            let u = crate::neural_deform::any_perpendicular_unit(n);
            let v = n.cross(u).normalize();
            unique_cap.sort_by(|&a, &b| {
                let da = new_vertices[a] - cap_center;
                let db = new_vertices[b] - cap_center;
                let ang_a = da.dot(v).atan2(da.dot(u));
                let ang_b = db.dot(v).atan2(db.dot(u));
                ang_a.total_cmp(&ang_b)
            });
            new_faces.push(unique_cap);
            new_neighbors.push(neighbor_seed);
        }

        // Compact unused vertices.
        let mut remap = vec![usize::MAX; new_vertices.len()];
        let mut compacted_verts = Vec::new();
        for face in &mut new_faces {
            for vid in face.iter_mut() {
                if remap[*vid] == usize::MAX {
                    remap[*vid] = compacted_verts.len();
                    compacted_verts.push(new_vertices[*vid]);
                }
                *vid = remap[*vid];
            }
        }

        self.vertices = compacted_verts;
        self.faces = new_faces;
        self.face_neighbor_ids = new_neighbors;
    }
}

/// A watertight convex Voronoi fracture shard produced by [`slice_convex_hull_voronoi_cells`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct VoronoiShardCell {
    pub seed_index: usize,
    pub seed_position: Vec3,
    pub polyhedron: ConvexPolyhedron,
    pub volume: f32,
    pub centroid: Vec3,
    /// Neighbor contact records `(neighbor_seed_index, shared_area, interface_centroid)`.
    pub neighbor_contacts: Vec<(usize, f32, Vec3)>,
}

/// Clip a convex polyhedron against 3D Voronoi seed bisecting planes
/// $\operatorname{dot}(p - \frac{s_i + s_j}{2}, s_j - s_i) \le 0$ to generate exact
/// watertight convex shard cells (`PlanarCut` / `FVoronoiDiagram`).
#[must_use]
pub fn slice_convex_hull_voronoi_cells(
    hull: &ConvexPolyhedron,
    seeds: &[Vec3],
) -> Vec<VoronoiShardCell> {
    if hull.is_empty() || seeds.is_empty() {
        return Vec::new();
    }

    let mut cells = Vec::with_capacity(seeds.len());
    for (i, &si) in seeds.iter().enumerate() {
        let mut poly = hull.clone();
        for (j, &sj) in seeds.iter().enumerate() {
            if i == j {
                continue;
            }
            let diff = sj - si;
            if diff.length_squared() <= 1e-10 {
                continue;
            }
            let midpoint = 0.5 * (si + sj);
            poly.clip_half_space(midpoint, diff, Some(j));
            if poly.is_empty() {
                break;
            }
        }
        let (volume, centroid) = poly.volume_and_centroid();
        if volume <= 1e-7 || poly.is_empty() {
            continue;
        }
        let mut neighbor_contacts = Vec::new();
        for (face_idx, nbr_opt) in poly.face_neighbor_ids.iter().enumerate() {
            if let Some(nbr) = *nbr_opt {
                let (area, face_center) = poly.face_area_and_centroid(face_idx);
                if area > 1e-7 {
                    neighbor_contacts.push((nbr, area, face_center));
                }
            }
        }
        cells.push(VoronoiShardCell {
            seed_index: i,
            seed_position: si,
            polyhedron: poly,
            volume,
            centroid,
            neighbor_contacts,
        });
    }
    cells
}

/// Convenience helper slicing an AABB `[min, max]` against 3D Voronoi seeds.
#[must_use]
pub fn slice_aabb_voronoi_cells(min: Vec3, max: Vec3, seeds: &[Vec3]) -> Vec<VoronoiShardCell> {
    let hull = ConvexPolyhedron::from_aabb(min, max);
    slice_convex_hull_voronoi_cells(&hull, seeds)
}

/// Hierarchical chunk node inside [`BlastSupportHierarchy`] (`NvBlastChunk`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct BlastChunkNode {
    pub id: u32,
    pub parent_id: Option<u32>,
    pub children: Vec<u32>,
    pub centroid: Vec3,
    pub volume: f32,
    pub mass_kg: f32,
    pub is_world_anchored: bool,
    pub active_chunk: bool,
    pub health: f32,
}

/// Support graph bond connecting two Blast chunks (`NvBlastBond`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct BlastSupportBond {
    pub chunk_a: u32,
    pub chunk_b: u32,
    pub normal: Vec3,
    pub area: f32,
    pub centroid: Vec3,
    /// Maximum normal compressive/tensile stress (Pa-equivalent) before failure.
    pub max_compressive_stress: f32,
    /// Maximum shear/bending stress (Pa-equivalent) before failure.
    pub max_shear_stress: f32,
    pub health: f32,
    pub intact: bool,
    pub last_compressive_stress: f32,
    pub last_shear_stress: f32,
    pub last_combined_stress: f32,
}

/// Stress solver parameters mirroring UE 4.27 `Nv::Blast::ExtStressSolverSettings`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct BlastStressSettings {
    pub hardness: f32,
    pub stress_linear_factor: f32,
    pub stress_angular_factor: f32,
    pub solver_iterations: u32,
    pub gravity: Vec3,
}

impl Default for BlastStressSettings {
    fn default() -> Self {
        Self {
            hardness: 1.0,
            stress_linear_factor: 0.25,
            stress_angular_factor: 0.75,
            solver_iterations: 24,
            gravity: Vec3::new(0.0, -9.81, 0.0),
        }
    }
}

/// Parent->child promotion record emitted when a Blast composite chunk splits.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct BlastPromotionEvent {
    pub parent_id: u32,
    pub promoted_children: Vec<u32>,
}

/// Report emitted from [`BlastSupportHierarchy::solve_stress_and_fracture`].
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct BlastSolverReport {
    pub broken_bonds: Vec<(u32, u32)>,
    pub promotions: Vec<BlastPromotionEvent>,
    pub detached_islands: Vec<Vec<u32>>,
}

/// UE 4.27 `BlastPlugin` hierarchical support-graph compressive/shear stress solver.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct BlastSupportHierarchy {
    pub nodes: BTreeMap<u32, BlastChunkNode>,
    pub bonds: Vec<BlastSupportBond>,
    pub external_forces: BTreeMap<u32, Vec3>,
    pub settings: BlastStressSettings,
}

impl BlastSupportHierarchy {
    /// Create a new empty Blast hierarchy with default settings.
    #[must_use]
    pub fn new(settings: BlastStressSettings) -> Self {
        Self {
            nodes: BTreeMap::new(),
            bonds: Vec::new(),
            external_forces: BTreeMap::new(),
            settings,
        }
    }

    /// Build from the neutral authoring document (fracture levels, clusters and exact contact
    /// faces). Only the root chunks start active; impacts promote them level by level.
    ///
    /// # Errors
    /// See [`SupportHierarchyDesc::validate`].
    pub fn from_support_desc(
        desc: &SupportHierarchyDesc,
        settings: BlastStressSettings,
    ) -> Result<Self, SupportError> {
        desc.validate()?;
        let mut out = Self::new(settings);
        for c in &desc.chunks {
            out.nodes.insert(
                c.id,
                BlastChunkNode {
                    id: c.id,
                    parent_id: c.parent,
                    children: Vec::new(),
                    centroid: c.centroid,
                    volume: c.volume,
                    mass_kg: c.mass_kg,
                    is_world_anchored: c.anchored,
                    active_chunk: c.parent.is_none(),
                    health: 1.0,
                },
            );
        }
        for c in &desc.chunks {
            if let Some(p) = c.parent.and_then(|p| out.nodes.get_mut(&p)) {
                p.children.push(c.id);
            }
        }
        for b in &desc.bonds {
            out.add_bond(
                b.a,
                b.b,
                b.area,
                b.normal_strength_pa,
                b.shear_strength_pa,
                b.normal_strength_pa.max(b.shear_strength_pa),
            );
            if let Some(bond) = out.bonds.last_mut() {
                bond.normal = b.normal;
                bond.centroid = b.centroid;
            }
        }
        Ok(out)
    }

    /// Number of chunks that exist as pieces right now.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.nodes.values().filter(|n| n.active_chunk).count()
    }

    /// `id` and all its ancestors, nearest first.
    fn lineage(&self, id: u32) -> Vec<u32> {
        let mut out = vec![id];
        while let Some(p) = out
            .last()
            .and_then(|i| self.nodes.get(i))
            .and_then(|n| n.parent_id)
        {
            if out.contains(&p) {
                break;
            }
            out.push(p);
        }
        out
    }

    /// Insert a chunk node into the hierarchy.
    pub fn add_node(&mut self, node: BlastChunkNode) {
        let id = node.id;
        let parent = node.parent_id;
        self.nodes.insert(id, node);
        if let Some(pid) = parent
            && let Some(parent_node) = self.nodes.get_mut(&pid)
            && !parent_node.children.contains(&id)
        {
            parent_node.children.push(id);
        }
    }

    /// Add an intact structural support bond between `chunk_a` and `chunk_b`.
    pub fn add_bond(
        &mut self,
        chunk_a: u32,
        chunk_b: u32,
        area: f32,
        max_compressive_stress: f32,
        max_shear_stress: f32,
        health: f32,
    ) {
        let ca = self.nodes.get(&chunk_a).map_or(Vec3::ZERO, |n| n.centroid);
        let cb = self.nodes.get(&chunk_b).map_or(Vec3::ZERO, |n| n.centroid);
        let normal = (cb - ca).normalize_or(Vec3::Y);
        let centroid = 0.5 * (ca + cb);
        self.bonds.push(BlastSupportBond {
            chunk_a,
            chunk_b,
            normal,
            area: area.max(1e-4),
            centroid,
            max_compressive_stress: max_compressive_stress.max(1e-3),
            max_shear_stress: max_shear_stress.max(1e-3),
            health: health.max(1e-3),
            intact: true,
            last_compressive_stress: 0.0,
            last_shear_stress: 0.0,
            last_combined_stress: 0.0,
        });
    }

    /// Apply an external static/impact force vector (N) to a support node.
    pub fn add_external_force(&mut self, chunk_id: u32, force_newtons: Vec3) {
        *self.external_forces.entry(chunk_id).or_insert(Vec3::ZERO) += force_newtons;
    }

    /// Promote an active parent chunk to its immediate children (`NvBlastActorSplit`),
    /// returning the promoted child IDs if any existed.
    pub fn promote_chunk(&mut self, parent_id: u32) -> Option<BlastPromotionEvent> {
        let children = {
            let parent = self.nodes.get_mut(&parent_id)?;
            if !parent.active_chunk || parent.children.is_empty() {
                return None;
            }
            parent.active_chunk = false;
            parent.children.clone()
        };
        for &cid in &children {
            if let Some(child) = self.nodes.get_mut(&cid) {
                child.active_chunk = true;
            }
        }
        Some(BlastPromotionEvent {
            parent_id,
            promoted_children: children,
        })
    }

    /// Solve static linear & angular load paths across intact support bonds, sever overstressed
    /// bonds, promote any fractured composite parents to child chunks, and identify detached islands.
    pub fn solve_stress_and_fracture(&mut self) -> BlastSolverReport {
        let node_count = self.nodes.len();
        let mut id_to_dense: std::collections::HashMap<u32, usize> =
            std::collections::HashMap::with_capacity(node_count);
        let mut node_anchored = Vec::with_capacity(node_count);
        let mut node_centroid = Vec::with_capacity(node_count);
        let mut node_vol_clamped = Vec::with_capacity(node_count);
        let mut base_force = Vec::with_capacity(node_count);

        for (dense_idx, (&id, node)) in self.nodes.iter().enumerate() {
            id_to_dense.insert(id, dense_idx);
            node_anchored.push(node.is_world_anchored);
            node_centroid.push(node.centroid);
            node_vol_clamped.push(node.volume.max(0.1));
            let ext = self
                .external_forces
                .get(&id)
                .copied()
                .unwrap_or(Vec3::ZERO);
            let grav = if node.is_world_anchored {
                Vec3::ZERO
            } else {
                self.settings.gravity * node.mass_kg
            };
            base_force.push(ext + grav);
        }

        // Precompute virtual stiffness and endpoint indices once before iterative relaxation.
        // Bonds referencing a missing chunk ID degrade safely (zero endpoint displacement) instead
        // of panicking on map indexing.
        struct ResolvedBond {
            idx_a: Option<usize>,
            idx_b: Option<usize>,
            k: f32,
            ra: Vec3,
            rb: Vec3,
            k_area: f32,
        }

        let resolved_bonds: Vec<ResolvedBond> = self
            .bonds
            .iter()
            .map(|b| {
                let idx_a = id_to_dense.get(&b.chunk_a).copied();
                let idx_b = id_to_dense.get(&b.chunk_b).copied();
                let ca = idx_a.map_or(Vec3::ZERO, |i| node_centroid[i]);
                let cb = idx_b.map_or(Vec3::ZERO, |i| node_centroid[i]);
                let len = (cb - ca).length().max(0.1);
                // No larger floor: a sliver face as stiff as a real one would carry the same
                // force on a fraction of the area and break under plain weight.
                let k = (b.area / len).max(1e-5);
                ResolvedBond {
                    idx_a,
                    idx_b,
                    k,
                    ra: b.centroid - ca,
                    rb: b.centroid - cb,
                    k_area: k * b.area,
                }
            })
            .collect();

        let mut disp = vec![Vec3::ZERO; node_count];
        let mut rot = vec![Vec3::ZERO; node_count];
        let mut sum_f = vec![Vec3::ZERO; node_count];
        let mut sum_t = vec![Vec3::ZERO; node_count];
        let mut sum_k = vec![0.0_f32; node_count];

        // Iterative linear + angular force equilibrium relaxation (ExtStressSolver::update).
        let iters = self.settings.solver_iterations.max(1);
        for _ in 0..iters {
            sum_f.copy_from_slice(&base_force);
            sum_t.fill(Vec3::ZERO);
            sum_k.fill(0.0);

            for (bi, bond) in self.bonds.iter().enumerate() {
                if !bond.intact {
                    continue;
                }
                let rb = &resolved_bonds[bi];
                let (disp_a, rot_a) = rb
                    .idx_a
                    .map_or((Vec3::ZERO, Vec3::ZERO), |i| (disp[i], rot[i]));
                let (disp_b, rot_b) = rb
                    .idx_b
                    .map_or((Vec3::ZERO, Vec3::ZERO), |i| (disp[i], rot[i]));

                let ua = disp_a + rot_a.cross(rb.ra);
                let ub = disp_b + rot_b.cross(rb.rb);
                let f_ab = (ub - ua) * rb.k; // Force exerted on A by B
                let tau_ab = (rot_b - rot_a) * rb.k_area;

                if let Some(ia) = rb.idx_a {
                    sum_f[ia] += f_ab;
                    sum_t[ia] += rb.ra.cross(f_ab) + tau_ab;
                    sum_k[ia] += rb.k;
                }
                if let Some(ib) = rb.idx_b {
                    sum_f[ib] -= f_ab;
                    sum_t[ib] += rb.rb.cross(-f_ab) - tau_ab;
                    sum_k[ib] += rb.k;
                }
            }

            for i in 0..node_count {
                if node_anchored[i] {
                    continue;
                }
                let k_tot = sum_k[i];
                if k_tot > 1e-6 {
                    let df = sum_f[i] / k_tot;
                    let dt = sum_t[i] / (k_tot * node_vol_clamped[i]);
                    disp[i] += df * 0.65;
                    rot[i] += dt * 0.5;
                }
            }
        }

        // Compute per-bond normal compressive stress & shear/angular stress and sever overstressed bonds.
        let mut report = BlastSolverReport::default();
        let hardness = self.settings.hardness.max(1e-4);
        let mut impacted_parents: BTreeSet<u32> = BTreeSet::new();

        for (bi, bond) in self.bonds.iter_mut().enumerate() {
            if !bond.intact {
                continue;
            }
            let rb = &resolved_bonds[bi];
            let (disp_a, rot_a) = rb
                .idx_a
                .map_or((Vec3::ZERO, Vec3::ZERO), |i| (disp[i], rot[i]));
            let (disp_b, rot_b) = rb
                .idx_b
                .map_or((Vec3::ZERO, Vec3::ZERO), |i| (disp[i], rot[i]));

            let ua = disp_a + rot_a.cross(rb.ra);
            let ub = disp_b + rot_b.cross(rb.rb);
            let f_ab = (ub - ua) * rb.k;
            let f_normal = f_ab.dot(bond.normal);
            let f_shear = (f_ab - bond.normal * f_normal).length();
            let ang_torque = (rot_b - rot_a).length() * rb.k_area;

            let comp_stress = f_normal.abs() / bond.area;
            let shear_stress = f_shear / bond.area;
            let angular_stress = ang_torque / bond.area.powf(1.5).max(1e-4);
            let combined = (comp_stress.max(shear_stress) * self.settings.stress_linear_factor
                + angular_stress * self.settings.stress_angular_factor)
                / hardness;

            bond.last_compressive_stress = comp_stress;
            bond.last_shear_stress = shear_stress;
            bond.last_combined_stress = combined;

            if comp_stress > bond.max_compressive_stress
                || shear_stress > bond.max_shear_stress
                || combined > bond.health
            {
                bond.intact = false;
                bond.health = 0.0;
                report.broken_bonds.push((bond.chunk_a, bond.chunk_b));
                impacted_parents.insert(bond.chunk_a);
                impacted_parents.insert(bond.chunk_b);
            }
        }

        // Hierarchical parent -> child chunk promotion whenever an active composite chunk loses a bond
        // or its parent health drops below zero.
        // A broken bond between chunks below one composite splits that composite and everything
        // above it. Composites that only lost an outer bond stay whole. Parents first, so that
        // a chain of levels opens in one solve.
        // Bonds between separate objects (no common composite) open the struck composite.
        let mut split: BTreeSet<u32> = BTreeSet::new();
        let mut outer: BTreeSet<u32> = BTreeSet::new();
        for &(a, b) in &report.broken_bonds {
            let (la, lb) = (self.lineage(a), self.lineage(b));
            let before = split.len();
            split.extend(la.iter().skip(1).filter(|x| lb[1..].contains(x)));
            if split.len() == before && !la[1..].iter().any(|x| lb[1..].contains(x)) {
                outer.extend([a, b]);
            }
        }
        let mut chain: Vec<(usize, u32)> = split
            .iter()
            .map(|&id| (self.lineage(id).len(), id))
            .collect();
        chain.sort_unstable();
        for (_, id) in chain {
            if let Some(ev) = self.promote_chunk(id) {
                report.promotions.push(ev);
            }
        }
        let candidate_ids: Vec<u32> = self.nodes.keys().copied().collect();
        for id in candidate_ids {
            let should_promote = {
                let node = &self.nodes[&id];
                let child_broken = node.children.iter().any(|cid| outer.contains(cid));
                node.active_chunk
                    && !node.children.is_empty()
                    && (impacted_parents.contains(&id) || child_broken || node.health <= 0.0)
            };
            if should_promote && let Some(ev) = self.promote_chunk(id) {
                report.promotions.push(ev);
            }
        }

        // Discover connected support components unreachable from world-anchored nodes.
        let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for &id in self.nodes.keys() {
            adj.insert(id, Vec::new());
        }
        for bond in &self.bonds {
            if bond.intact {
                adj.entry(bond.chunk_a).or_default().push(bond.chunk_b);
                adj.entry(bond.chunk_b).or_default().push(bond.chunk_a);
            }
        }

        let mut anchored_reachable = BTreeSet::new();
        let mut queue = VecDeque::new();
        for (&id, node) in &self.nodes {
            if node.is_world_anchored {
                anchored_reachable.insert(id);
                queue.push_back(id);
            }
        }
        while let Some(curr) = queue.pop_front() {
            if let Some(nbrs) = adj.get(&curr) {
                for &nbr in nbrs {
                    if anchored_reachable.insert(nbr) {
                        queue.push_back(nbr);
                    }
                }
            }
        }

        // Composites whose chunks carry the bonds are not islands of their own.
        let bonded: BTreeSet<u32> = self
            .bonds
            .iter()
            .flat_map(|b| [b.chunk_a, b.chunk_b])
            .collect();
        let mut visited = BTreeSet::new();
        for (&id, node) in &self.nodes {
            if !node.children.is_empty() && !bonded.contains(&id) {
                continue;
            }
            if anchored_reachable.contains(&id) || !visited.insert(id) {
                continue;
            }
            let mut island = Vec::new();
            let mut comp_q = VecDeque::new();
            comp_q.push_back(id);
            while let Some(curr) = comp_q.pop_front() {
                island.push(curr);
                if let Some(nbrs) = adj.get(&curr) {
                    for &nbr in nbrs {
                        if !anchored_reachable.contains(&nbr) && visited.insert(nbr) {
                            comp_q.push_back(nbr);
                        }
                    }
                }
            }
            island.sort_unstable();
            report.detached_islands.push(island);
        }

        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blowing_bottom_pillars_collapses_entire_upper_tower_with_mass_conservation() {
        let mut graph = StructuralStressGraph::new();

        let corners = [
            (-2.0_f32, -2.0_f32),
            (2.0_f32, -2.0_f32),
            (2.0_f32, 2.0_f32),
            (-2.0_f32, 2.0_f32),
        ];

        // Story 1: 4 ground-anchored pillars (IDs 1..=4).
        for (i, &(x, z)) in corners.iter().enumerate() {
            let id = (i + 1) as u32;
            graph.add_piece(StructuralPiece::new(
                id,
                Vec3::new(x, 1.5, z),
                Vec3::new(0.4, 1.5, 0.4),
                800.0,
                StructuralMaterial::Stone,
                true,
            ));
        }

        // Story 2: 4 mid pillars (IDs 5..=8), supported by ground pillars.
        for (i, &(x, z)) in corners.iter().enumerate() {
            let id = (i + 5) as u32;
            graph.add_piece(StructuralPiece::new(
                id,
                Vec3::new(x, 4.5, z),
                Vec3::new(0.4, 1.5, 0.4),
                700.0,
                StructuralMaterial::Stone,
                false,
            ));
            assert!(graph.connect((i + 1) as u32, id));
        }

        // Story 3: 4 roof slabs (IDs 9..=12), supported by mid pillars and tied to each other.
        for (i, &(x, z)) in corners.iter().enumerate() {
            let id = (i + 9) as u32;
            graph.add_piece(StructuralPiece::new(
                id,
                Vec3::new(x * 0.5, 6.5, z * 0.5),
                Vec3::new(1.5, 0.4, 1.5),
                600.0,
                StructuralMaterial::ReinforcedConcrete,
                false,
            ));
            assert!(graph.connect((i + 5) as u32, id));
        }
        // Tie roof slabs together in a ring.
        assert!(graph.connect(9, 10));
        assert!(graph.connect(10, 11));
        assert!(graph.connect(11, 12));
        assert!(graph.connect(12, 9));

        let total_initial_mass: f32 = graph.pieces().iter().map(|p| p.mass_kg).sum();
        assert!((total_initial_mass - 8_400.0).abs() < 1e-3);

        // Detonate C4 at the base of the ground pillars (y=0.5, radius=2.8):
        // reaches all 4 ground pillars (closest AABB point ~2.26m away), while staying
        // strictly below the mid pillars (closest AABB point ~3.37m away).
        let (receipt, debris) = graph.apply_explosion(Vec3::new(0.0, 0.5, 0.0), 2.8, 5_000.0, 6);

        assert_eq!(receipt.pieces_destroyed_by_blast, 4);
        assert_eq!(receipt.pieces_collapsed_by_gravity, 8);
        assert_eq!(receipt.surviving_pieces, 0);
        assert_eq!(receipt.debris_chunks_spawned, 12 * 6);
        assert_eq!(debris.len(), 72);

        // Verify strict physical mass conservation across all spawned Voronoi debris chunks.
        let total_debris_mass: f32 = debris.iter().map(|c| c.mass_kg).sum();
        assert!(
            (total_debris_mass - total_initial_mass).abs() < 1e-2,
            "mass not conserved: initial={total_initial_mass}, debris={total_debris_mass}"
        );

        // Verify sub-millisecond structural solve + fracture performance.
        assert!(
            receipt.elapsed_us < 1_000,
            "expected sub-millisecond collapse solve, got {} us",
            receipt.elapsed_us
        );
    }

    #[test]
    fn redundant_support_pillar_keeps_bridge_standing_when_one_side_damaged() {
        let mut graph = StructuralStressGraph::new();

        // Left ground-anchored steel pillar (ID 1).
        graph.add_piece(StructuralPiece::new(
            1,
            Vec3::new(-5.0, 2.0, 0.0),
            Vec3::new(0.6, 2.0, 0.6),
            2_000.0,
            StructuralMaterial::Steel,
            true,
        ));
        // Right ground-anchored steel pillar (ID 2).
        graph.add_piece(StructuralPiece::new(
            2,
            Vec3::new(5.0, 2.0, 0.0),
            Vec3::new(0.6, 2.0, 0.6),
            2_000.0,
            StructuralMaterial::Steel,
            true,
        ));
        // Bridge deck spanning both pillars (ID 3), well within a single Steel pillar's 45,000 kg capacity.
        graph.add_piece(StructuralPiece::new(
            3,
            Vec3::new(0.0, 4.5, 0.0),
            Vec3::new(5.5, 0.5, 1.5),
            8_000.0,
            StructuralMaterial::ReinforcedConcrete,
            false,
        ));

        assert!(graph.connect(1, 3));
        assert!(graph.connect(2, 3));

        // Detonate a localized charge right on the left pillar (ID 1), leaving right pillar (ID 2)
        // and deck (ID 3) outside the lethal blast zone.
        let (receipt, debris) = graph.apply_explosion(Vec3::new(-5.0, 1.0, 0.0), 2.2, 12_000.0, 4);

        assert_eq!(receipt.pieces_destroyed_by_blast, 1);
        assert_eq!(receipt.pieces_collapsed_by_gravity, 0);
        assert_eq!(receipt.surviving_pieces, 2);
        assert_eq!(receipt.debris_chunks_spawned, 4);

        assert!(!graph.piece(1).expect("left pillar exists").intact);
        assert!(graph.piece(2).expect("right pillar exists").intact);
        assert!(graph.piece(3).expect("bridge deck exists").intact);

        // Verify mass conservation for the destroyed left pillar.
        let debris_mass: f32 = debris.iter().map(|c| c.mass_kg).sum();
        assert!((debris_mass - 2_000.0).abs() < 1e-3);
    }

    #[test]
    fn overloaded_remaining_pillar_triggers_cascading_collapse() {
        let mut graph = StructuralStressGraph::new();

        // Two wooden pillars (max_load_kg = 1500 each) supporting a 2000 kg stone lintel.
        // Together they hold 2000 / 2 + 200 = 1200 kg <= 1500 kg each.
        // Alone, the survivor must hold 2000 + 200 = 2200 kg > 1500 kg -> overload collapse!
        graph.add_piece(StructuralPiece::new(
            1,
            Vec3::new(-3.0, 1.0, 0.0),
            Vec3::new(0.3, 1.0, 0.3),
            200.0,
            StructuralMaterial::Wood,
            true,
        ));
        graph.add_piece(StructuralPiece::new(
            2,
            Vec3::new(3.0, 1.0, 0.0),
            Vec3::new(0.3, 1.0, 0.3),
            200.0,
            StructuralMaterial::Wood,
            true,
        ));
        graph.add_piece(StructuralPiece::new(
            3,
            Vec3::new(0.0, 2.4, 0.0),
            Vec3::new(3.2, 0.4, 0.5),
            2_000.0,
            StructuralMaterial::Stone,
            false,
        ));
        assert!(graph.connect(1, 3));
        assert!(graph.connect(2, 3));

        let (receipt, debris) = graph.apply_explosion(Vec3::new(-3.0, 1.0, 0.0), 1.2, 400.0, 3);

        assert_eq!(receipt.pieces_destroyed_by_blast, 1);
        assert_eq!(receipt.pieces_collapsed_by_gravity, 2);
        assert_eq!(receipt.surviving_pieces, 0);
        assert_eq!(debris.len(), 9);

        let debris_mass: f32 = debris.iter().map(|c| c.mass_kg).sum();
        assert!((debris_mass - 2_400.0).abs() < 1e-2);
    }

    #[test]
    fn voronoi_fracture_is_fully_deterministic() {
        let build = || {
            let mut g = StructuralStressGraph::new();
            g.add_piece(StructuralPiece::new(
                10,
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 1.0),
                500.0,
                StructuralMaterial::Stone,
                true,
            ));
            g
        };

        let mut g1 = build();
        let mut g2 = build();

        let (r1, d1) = g1.apply_explosion(Vec3::new(0.2, 0.5, -0.3), 3.0, 1_500.0, 8);
        let (r2, d2) = g2.apply_explosion(Vec3::new(0.2, 0.5, -0.3), 3.0, 1_500.0, 8);

        assert_eq!(r1.pieces_destroyed_by_blast, r2.pieces_destroyed_by_blast);
        assert_eq!(r1.debris_chunks_spawned, r2.debris_chunks_spawned);
        assert_eq!(d1, d2);
    }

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
        let receipt =
            g.apply_impact_impulse(Vec3::new(0.0, 1.0, 0.0), Vec3::new(50.0, 0.0, 0.0), 1.5);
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
        assert!(
            y_after < y_before,
            "released island chunk positions must fall under gravity"
        );
        assert!(g.chunk(1).expect("chunk 1 anchored").position.y == 0.5);
    }

    #[test]
    fn destruction_redundant_anchors_keep_span_static_until_all_paths_sever() {
        let mut g = StrainDestructionGraph::new();
        // Left anchor (1), right anchor (2), center lintel (3) bonded to both.
        g.add_chunk(FractureChunkNode::new(
            1,
            Vec3::new(-2.0, 0.5, 0.0),
            Vec3::splat(0.5),
            400.0,
            true,
        ));
        g.add_chunk(FractureChunkNode::new(
            2,
            Vec3::new(2.0, 0.5, 0.0),
            Vec3::splat(0.5),
            400.0,
            true,
        ));
        g.add_chunk(FractureChunkNode::new(
            3,
            Vec3::new(0.0, 1.5, 0.0),
            Vec3::new(2.0, 0.4, 0.5),
            600.0,
            false,
        ));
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
        assert!(
            (g.anchored_mass() + g.released_islands()[0].mass_kg - g.total_mass()).abs() < 1e-4
        );
    }

    #[test]
    fn voronoi_half_space_cutter_conserves_2x2x2_box_volume() {
        let seeds = vec![
            Vec3::new(-0.5, -0.4, -0.3),
            Vec3::new(0.6, -0.5, -0.2),
            Vec3::new(-0.4, 0.6, -0.4),
            Vec3::new(0.5, 0.5, 0.1),
            Vec3::new(-0.3, -0.2, 0.7),
            Vec3::new(0.4, 0.3, 0.65),
            Vec3::new(0.0, 0.0, 0.0),
        ];
        let cells = slice_aabb_voronoi_cells(Vec3::splat(-1.0), Vec3::splat(1.0), &seeds);
        assert_eq!(cells.len(), seeds.len());
        let sum_vol: f32 = cells.iter().map(|c| c.volume).sum();
        assert!(
            (sum_vol - 8.0).abs() < 1e-2,
            "2x2x2 Voronoi cell volumes must sum to 8.0, got {sum_vol}"
        );
        for cell in &cells {
            assert!(cell.volume > 0.0);
            assert!(cell.polyhedron.vertices.len() >= 4);
            assert!(cell.polyhedron.faces.len() >= 4);
            assert!(!cell.neighbor_contacts.is_empty());
        }
    }

    #[test]
    fn voronoi_convex_hull_clipping_produces_watertight_symmetric_halves() {
        let box_hull = ConvexPolyhedron::from_aabb(Vec3::ZERO, Vec3::new(4.0, 2.0, 2.0));
        let (orig_vol, _) = box_hull.volume_and_centroid();
        assert!((orig_vol - 16.0).abs() < 1e-5);

        let seeds = vec![Vec3::new(1.0, 1.0, 1.0), Vec3::new(3.0, 1.0, 1.0)];
        let cells = slice_convex_hull_voronoi_cells(&box_hull, &seeds);
        assert_eq!(cells.len(), 2);
        assert!((cells[0].volume - 8.0).abs() < 1e-3);
        assert!((cells[1].volume - 8.0).abs() < 1e-3);
        assert!((cells[0].centroid.x - 1.0).abs() < 1e-3);
        assert!((cells[1].centroid.x - 3.0).abs() < 1e-3);
        // Shared face area on x=2 plane is 2 * 2 = 4.0
        assert!((cells[0].neighbor_contacts[0].1 - 4.0).abs() < 1e-3);
    }

    #[test]
    fn blast_hierarchy_breaks_overstressed_bond_promotes_children_and_detaches_island() {
        let mut blast = BlastSupportHierarchy::new(BlastStressSettings {
            hardness: 1.0,
            stress_linear_factor: 0.25,
            stress_angular_factor: 0.75,
            solver_iterations: 32,
            gravity: Vec3::new(0.0, -9.81, 0.0),
        });

        // Node 1: world-anchored foundation; Node 2: composite pillar active chunk with leaf children 3 & 4.
        blast.add_node(BlastChunkNode {
            id: 1,
            parent_id: None,
            children: vec![],
            centroid: Vec3::new(0.0, 0.0, 0.0),
            volume: 2.0,
            mass_kg: 5000.0,
            is_world_anchored: true,
            active_chunk: true,
            health: 100.0,
        });
        blast.add_node(BlastChunkNode {
            id: 2,
            parent_id: None,
            children: vec![3, 4],
            centroid: Vec3::new(0.0, 2.0, 0.0),
            volume: 2.0,
            mass_kg: 2000.0,
            is_world_anchored: false,
            active_chunk: true,
            health: 100.0,
        });
        blast.add_node(BlastChunkNode {
            id: 3,
            parent_id: Some(2),
            children: vec![],
            centroid: Vec3::new(-0.5, 2.0, 0.0),
            volume: 1.0,
            mass_kg: 1000.0,
            is_world_anchored: false,
            active_chunk: false,
            health: 50.0,
        });
        blast.add_node(BlastChunkNode {
            id: 4,
            parent_id: Some(2),
            children: vec![],
            centroid: Vec3::new(0.5, 2.0, 0.0),
            volume: 1.0,
            mass_kg: 1000.0,
            is_world_anchored: false,
            active_chunk: false,
            health: 50.0,
        });

        blast.add_bond(1, 2, 1.0, 50_000.0, 10_000.0, 100_000.0);
        // Apply extreme lateral shear force exceeding bond's max_shear_stress (10,000).
        blast.add_external_force(2, Vec3::new(45_000.0, 0.0, 0.0));

        let report = blast.solve_stress_and_fracture();
        assert_eq!(report.broken_bonds, vec![(1, 2)]);
        assert!(
            !blast.nodes[&2].active_chunk,
            "parent 2 must deactivate after promotion"
        );
        assert!(blast.nodes[&3].active_chunk && blast.nodes[&4].active_chunk);
        assert_eq!(
            report.promotions,
            vec![BlastPromotionEvent {
                parent_id: 2,
                promoted_children: vec![3, 4]
            }]
        );
        assert!(!report.detached_islands.is_empty());
    }

    #[test]
    fn blast_hierarchy_survives_under_safe_compressive_load() {
        let mut blast = BlastSupportHierarchy::new(BlastStressSettings::default());
        blast.add_node(BlastChunkNode {
            id: 10,
            parent_id: None,
            children: vec![],
            centroid: Vec3::ZERO,
            volume: 1.0,
            mass_kg: 1000.0,
            is_world_anchored: true,
            active_chunk: true,
            health: 100.0,
        });
        blast.add_node(BlastChunkNode {
            id: 11,
            parent_id: None,
            children: vec![],
            centroid: Vec3::new(0.0, 1.0, 0.0),
            volume: 1.0,
            mass_kg: 100.0,
            is_world_anchored: false,
            active_chunk: true,
            health: 100.0,
        });
        blast.add_bond(10, 11, 1.0, 100_000.0, 100_000.0, 100_000.0);
        let report = blast.solve_stress_and_fracture();
        assert!(report.broken_bonds.is_empty());
        assert!(report.detached_islands.is_empty());
        assert!(blast.bonds[0].intact);
    }

    #[test]
    fn blast_hierarchy_missing_bond_chunk_does_not_panic() {
        let mut blast = BlastSupportHierarchy::new(BlastStressSettings {
            hardness: 1.0,
            stress_linear_factor: 0.25,
            stress_angular_factor: 0.75,
            solver_iterations: 16,
            gravity: Vec3::new(0.0, -9.81, 0.0),
        });
        blast.add_node(BlastChunkNode {
            id: 1,
            parent_id: None,
            children: vec![],
            centroid: Vec3::ZERO,
            volume: 1.0,
            mass_kg: 1000.0,
            is_world_anchored: true,
            active_chunk: true,
            health: 100.0,
        });
        blast.add_node(BlastChunkNode {
            id: 2,
            parent_id: None,
            children: vec![],
            centroid: Vec3::new(0.0, 1.5, 0.0),
            volume: 1.0,
            mass_kg: 250.0,
            is_world_anchored: false,
            active_chunk: true,
            health: 100.0,
        });
        // Valid intact bond plus three dangling bonds (missing chunk_a, missing chunk_b, both missing).
        blast.add_bond(1, 2, 1.0, 100_000.0, 100_000.0, 100_000.0);
        blast.add_bond(999, 2, 1.0, 100_000.0, 100_000.0, 100_000.0);
        blast.add_bond(2, 888, 1.0, 100_000.0, 100_000.0, 100_000.0);
        blast.add_bond(777, 666, 1.0, 100_000.0, 100_000.0, 100_000.0);
        blast.add_external_force(2, Vec3::new(500.0, 0.0, 0.0));

        let report = blast.solve_stress_and_fracture();
        assert!(report.broken_bonds.is_empty());
        for bond in &blast.bonds {
            assert!(bond.last_compressive_stress.is_finite());
            assert!(bond.last_shear_stress.is_finite());
            assert!(bond.last_combined_stress.is_finite());
        }
        assert!(blast.bonds[0].intact);
    }
}
