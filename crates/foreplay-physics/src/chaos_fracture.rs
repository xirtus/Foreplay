//! Structural Stress-Graph & Real-Time Voronoi Fracture (`chaos_fracture`).
//!
//! Foreplay's leaner, deterministic, zero-GC alternative to UE5 Chaos Destruction (`MPL-2.0`).
//! Models load-bearing structures as an undirected adjacency graph of [`StructuralPiece`]s,
//! resolves distance-attenuated blast damage, propagates ground-anchor connectivity (`O(V + E)`
//! BFS) and top-down vertical gravity loads, and deterministically fractures destroyed or
//! collapsed pieces into mass-conserving Voronoi [`FractureDebrisChunk`]s.

use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

use bevy_math::Vec3;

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
        let (Some(&idx_a), Some(&idx_b)) =
            (self.id_to_index.get(&a), self.id_to_index.get(&b))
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
            for (idx, (piece, &is_supported)) in
                self.pieces.iter_mut().zip(&supported).enumerate()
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
        let base_seed =
            (u64::from(piece.id) << 24) ^ ((i as u64) << 8) ^ 0xA5A5_5A5A_1234_5678;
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
        let (receipt, debris) = graph.apply_explosion(
            Vec3::new(0.0, 0.5, 0.0),
            2.8,
            5_000.0,
            6,
        );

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
        let (receipt, debris) = graph.apply_explosion(
            Vec3::new(-5.0, 1.0, 0.0),
            2.2,
            12_000.0,
            4,
        );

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

        let (receipt, debris) = graph.apply_explosion(
            Vec3::new(-3.0, 1.0, 0.0),
            1.2,
            400.0,
            3,
        );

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
}
