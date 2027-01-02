// SPDX-License-Identifier: MPL-2.0

//! 2D-to-3D garment pattern sewing, XPBD cloth draping with capsule collision,
//! graph-colored parallel constraint scheduling, topological mesh cutting,
//! multi-layer garment stencil ordering, per-vertex collider margins,
//! and quantized `i16` runtime bake cache.
//!
//! Clean-room extensions inspired by `ClothDD` (MIT, graph coloring) and
//! `three-drape` (`src/cut.ts`, `src/layers.ts`, `src/body.ts`).

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};

use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::body_mhr::BodyMeasurements;

/// A 2D sewing pattern panel with material stiffness parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatternPanel2D {
    /// Human-readable panel name (e.g. `"front_bodice"`, `"back_bodice"`).
    pub name: String,
    /// 2D pattern vertex coordinates (meters).
    pub vertices_2d: Vec<Vec2>,
    /// Triangle index triplets referencing `vertices_2d`.
    pub triangles: Vec<[u32; 3]>,
    /// Stretch stiffness in `0.0..=1.0` (`1.0` = inextensible).
    pub stretch_stiffness: f32,
    /// Bending stiffness in `0.0..=1.0` (`0.0` = limp, `1.0` = stiff).
    pub bend_stiffness: f32,
}

/// A seam stitching two directed boundary edges across two pattern panels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeamEdge {
    /// Index of the first `PatternPanel2D`.
    pub panel_a: usize,
    /// Vertex index pair `[v0, v1]` in `panel_a`.
    pub edge_a: [u32; 2],
    /// Index of the second `PatternPanel2D`.
    pub panel_b: usize,
    /// Vertex index pair `[v0, v1]` in `panel_b`.
    pub edge_b: [u32; 2],
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct DistanceConstraint {
    a: usize,
    b: usize,
    rest_length: f32,
    compliance: f32,
}

/// Extended Position Based Dynamics (XPBD) solver for sewing 2D pattern panels
/// into 3D garments and draping them over body collision capsules.
#[derive(Debug, Clone, PartialEq)]
pub struct GarmentDrapeSolver {
    /// Current 3D particle positions.
    pub particles: Vec<Vec3>,
    /// Previous substep 3D particle positions.
    pub prev_particles: Vec<Vec3>,
    /// Inverse particle mass (`0.0` = pinned).
    pub inv_mass: Vec<f32>,
    stretch_constraints: Vec<DistanceConstraint>,
    seam_constraints: Vec<DistanceConstraint>,
    bend_constraints: Vec<DistanceConstraint>,
    seam_pairs: Vec<(usize, usize)>,
    /// Per-particle extra collision margin (meters), e.g., around wrists/fingers.
    pub particle_margins: Vec<f32>,
}

impl GarmentDrapeSolver {
    /// Builds a 3D XPBD cloth solver from 2D pattern panels and seam edges.
    pub fn from_patterns(panels: &[PatternPanel2D], seams: &[SeamEdge]) -> Self {
        let mut particles = Vec::new();
        let mut inv_mass = Vec::new();
        let mut panel_offsets = Vec::with_capacity(panels.len());
        let mut stretch_constraints = Vec::new();
        let mut bend_constraints = Vec::new();

        for (panel_idx, panel) in panels.iter().enumerate() {
            let offset = particles.len();
            panel_offsets.push(offset);

            // Place panels at distinct Z offsets so front/back panels wrap cleanly
            // around the torso and seams pull them together.
            let z_offset = if panel_idx % 2 == 0 {
                0.15 + (panel_idx as f32) * 0.02
            } else {
                -0.15 - (panel_idx as f32) * 0.02
            };

            for &v2 in &panel.vertices_2d {
                particles.push(Vec3::new(v2.x, v2.y, z_offset));
            }

            let mut vertex_area = vec![0.0_f32; panel.vertices_2d.len()];
            let mut edge_to_opp: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
            let mut unique_edges: HashMap<(u32, u32), ()> = HashMap::new();

            for &tri in &panel.triangles {
                let [i0, i1, i2] = tri;
                let p0 = panel.vertices_2d[i0 as usize];
                let p1 = panel.vertices_2d[i1 as usize];
                let p2 = panel.vertices_2d[i2 as usize];
                let area = 0.5 * ((p1 - p0).perp_dot(p2 - p0)).abs();
                let share = (area / 3.0).max(1e-4);
                vertex_area[i0 as usize] += share;
                vertex_area[i1 as usize] += share;
                vertex_area[i2 as usize] += share;

                for &(u, v, opp) in &[(i0, i1, i2), (i1, i2, i0), (i2, i0, i1)] {
                    let key = ordered_pair(u, v);
                    unique_edges.insert(key, ());
                    edge_to_opp.entry(key).or_default().push(opp);
                }
            }

            for area in vertex_area {
                let mass = area.max(1e-3);
                inv_mass.push(1.0 / mass);
            }

            let stretch_compliance = stiffness_to_compliance(panel.stretch_stiffness, 1e-6);
            for (u, v) in unique_edges.into_keys() {
                let rest = panel.vertices_2d[u as usize].distance(panel.vertices_2d[v as usize]);
                stretch_constraints.push(DistanceConstraint {
                    a: offset + u as usize,
                    b: offset + v as usize,
                    rest_length: rest,
                    compliance: stretch_compliance,
                });
            }

            let bend_compliance = stiffness_to_compliance(panel.bend_stiffness, 1e-3);
            for opps in edge_to_opp.into_values() {
                if opps.len() == 2 {
                    let a = opps[0] as usize;
                    let b = opps[1] as usize;
                    let rest = panel.vertices_2d[a].distance(panel.vertices_2d[b]);
                    bend_constraints.push(DistanceConstraint {
                        a: offset + a,
                        b: offset + b,
                        rest_length: rest,
                        compliance: bend_compliance,
                    });
                }
            }
        }

        let mut seam_constraints = Vec::with_capacity(seams.len() * 2);
        let mut seam_pairs = Vec::with_capacity(seams.len() * 2);

        for seam in seams {
            let off_a = panel_offsets[seam.panel_a];
            let off_b = panel_offsets[seam.panel_b];
            for k in 0..2 {
                let va = off_a + seam.edge_a[k] as usize;
                let vb = off_b + seam.edge_b[k] as usize;
                seam_pairs.push((va, vb));
                seam_constraints.push(DistanceConstraint {
                    a: va,
                    b: vb,
                    rest_length: 0.0,
                    compliance: 1e-7,
                });
            }
        }

        let prev_particles = particles.clone();
        let particle_margins = vec![0.0_f32; particles.len()];
        Self {
            particles,
            prev_particles,
            inv_mass,
            stretch_constraints,
            seam_constraints,
            bend_constraints,
            seam_pairs,
            particle_margins,
        }
    }

    /// Sets an extra per-particle collision radius margin (meters).
    pub fn set_particle_margin(&mut self, index: usize, margin: f32) {
        if index < self.particle_margins.len() {
            self.particle_margins[index] = if margin.is_finite() {
                margin.max(0.0)
            } else {
                0.0
            };
        }
    }

    /// Applies per-vertex collider margins from a [`VertexColliderMargin`] table.
    pub fn apply_collider_margins(&mut self, margins: &VertexColliderMargin) {
        for (i, slot) in self.particle_margins.iter_mut().enumerate() {
            *slot = margins.margin_at(i);
        }
    }

    /// Builds a race-free greedy graph-colored constraint schedule over all stretch,
    /// seam, and bend distance constraints (inspired by `ClothDD`).
    #[must_use]
    pub fn build_graph_colored_batches(&self) -> GraphColorSchedule {
        let mut tagged = Vec::with_capacity(
            self.stretch_constraints.len()
                + self.seam_constraints.len()
                + self.bend_constraints.len(),
        );
        for (idx, c) in self.stretch_constraints.iter().enumerate() {
            tagged.push((GarmentConstraintKind::Stretch, idx, c.a, c.b));
        }
        for (idx, c) in self.seam_constraints.iter().enumerate() {
            tagged.push((GarmentConstraintKind::Seam, idx, c.a, c.b));
        }
        for (idx, c) in self.bend_constraints.iter().enumerate() {
            tagged.push((GarmentConstraintKind::Bend, idx, c.a, c.b));
        }
        GraphColorSchedule::from_tagged_constraints(&tagged)
    }

    /// Advances the cloth simulation by `dt` seconds using a precomputed
    /// [`GraphColorSchedule`] so every color batch is vertex-disjoint for SIMD/parallelism.
    pub fn step_xpbd_colored(
        &mut self,
        dt: f32,
        substeps: u32,
        body_capsules: &[(Vec3, Vec3, f32)],
        gravity: Vec3,
        schedule: &GraphColorSchedule,
    ) {
        if !dt.is_finite() || dt <= 0.0 || !gravity.is_finite() || self.particles.is_empty() {
            return;
        }
        let steps = substeps.max(1);
        let sub_dt = dt / steps as f32;
        let sub_dt2 = sub_dt * sub_dt;
        if !sub_dt2.is_finite() || sub_dt2 <= 0.0 {
            return;
        }
        let inv_dt2 = 1.0 / sub_dt2;
        if !inv_dt2.is_finite() {
            return;
        }
        let damping = 0.992_f32;
        let prepared = PreparedCapsules::new(body_capsules, &self.particle_margins);

        for _ in 0..steps {
            for i in 0..self.particles.len() {
                if self.inv_mass[i] <= 0.0 {
                    self.prev_particles[i] = self.particles[i];
                    continue;
                }
                let vel = (self.particles[i] - self.prev_particles[i]) * damping;
                self.prev_particles[i] = self.particles[i];
                self.particles[i] += vel + gravity * sub_dt2;
            }

            for batch in &schedule.batches {
                for cref in &batch.constraints {
                    let c = match cref.kind {
                        GarmentConstraintKind::Stretch => self.stretch_constraints[cref.index],
                        GarmentConstraintKind::Seam => self.seam_constraints[cref.index],
                        GarmentConstraintKind::Bend => self.bend_constraints[cref.index],
                    };
                    solve_single_distance_constraint(
                        c,
                        &mut self.particles,
                        &self.inv_mass,
                        inv_dt2,
                    );
                }
            }

            prepared.project(
                &mut self.particles,
                &self.inv_mass,
                &self.particle_margins,
            );
        }
    }

    /// Pins a particle in space (`inv_mass = 0.0`).
    pub fn pin_particle(&mut self, index: usize) {
        if index < self.inv_mass.len() {
            self.inv_mass[index] = 0.0;
        }
    }

    /// Returns the root-mean-square distance across all seam vertex pairs.
    pub fn seam_gap_rms(&self) -> f32 {
        if self.seam_pairs.is_empty() {
            return 0.0;
        }
        let sum_sq: f32 = self
            .seam_pairs
            .iter()
            .map(|&(a, b)| self.particles[a].distance_squared(self.particles[b]))
            .sum();
        (sum_sq / self.seam_pairs.len() as f32).sqrt()
    }

    /// Advances the cloth simulation by `dt` seconds split into `substeps` XPBD iterations.
    pub fn step_xpbd(
        &mut self,
        dt: f32,
        substeps: u32,
        body_capsules: &[(Vec3, Vec3, f32)],
        gravity: Vec3,
    ) {
        if !dt.is_finite() || dt <= 0.0 || !gravity.is_finite() || self.particles.is_empty() {
            return;
        }
        let steps = substeps.max(1);
        let sub_dt = dt / steps as f32;
        let sub_dt2 = sub_dt * sub_dt;
        if !sub_dt2.is_finite() || sub_dt2 <= 0.0 {
            return;
        }
        let inv_dt2 = 1.0 / sub_dt2;
        if !inv_dt2.is_finite() {
            return;
        }
        let damping = 0.992_f32;
        let prepared = PreparedCapsules::new(body_capsules, &self.particle_margins);

        for _ in 0..steps {
            // 1. Semi-implicit prediction.
            for i in 0..self.particles.len() {
                if self.inv_mass[i] <= 0.0 {
                    self.prev_particles[i] = self.particles[i];
                    continue;
                }
                let vel = (self.particles[i] - self.prev_particles[i]) * damping;
                self.prev_particles[i] = self.particles[i];
                self.particles[i] += vel + gravity * sub_dt2;
            }

            // 2. Solve stretch, seam, and bend constraints.
            solve_distance_constraints(
                &self.stretch_constraints,
                &mut self.particles,
                &self.inv_mass,
                inv_dt2,
            );
            solve_distance_constraints(
                &self.seam_constraints,
                &mut self.particles,
                &self.inv_mass,
                inv_dt2,
            );
            solve_distance_constraints(
                &self.bend_constraints,
                &mut self.particles,
                &self.inv_mass,
                inv_dt2,
            );

            // 3. Capsule collision projection with precomputed AABB pre-cull.
            prepared.project(
                &mut self.particles,
                &self.inv_mass,
                &self.particle_margins,
            );
        }
    }
}

/// Kind of distance constraint referenced in a [`GraphColorBatch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GarmentConstraintKind {
    Stretch,
    Seam,
    Bend,
}

/// Tagged reference to a constraint assigned to a specific color batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColoredConstraintRef {
    pub kind: GarmentConstraintKind,
    pub index: usize,
    pub a: usize,
    pub b: usize,
}

/// A set of vertex-disjoint constraints sharing zero particle indices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphColorBatch {
    pub color: usize,
    pub constraints: Vec<ColoredConstraintRef>,
}

/// Greedy graph-colored XPBD constraint schedule for race-free parallel/SIMD execution
/// (inspired by `ClothDD`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GraphColorSchedule {
    pub batches: Vec<GraphColorBatch>,
    pub num_colors: usize,
}

impl GraphColorSchedule {
    /// Colors tagged constraints `(kind, index, a, b)` greedily so no two constraints in
    /// the same batch share a vertex.
    #[must_use]
    pub fn from_tagged_constraints(
        constraints: &[(GarmentConstraintKind, usize, usize, usize)],
    ) -> Self {
        let mut max_v = 0_usize;
        for &(_, _, a, b) in constraints {
            max_v = max_v.max(a + 1).max(b + 1);
        }
        let mut vertex_colors: Vec<Vec<u64>> = vec![vec![0_u64]; max_v];
        let mut batches: Vec<GraphColorBatch> = Vec::new();

        for &(kind, index, a, b) in constraints {
            let color = find_first_free_color(&vertex_colors[a], &vertex_colors[b]);
            mark_vertex_color(&mut vertex_colors[a], color);
            mark_vertex_color(&mut vertex_colors[b], color);

            if color >= batches.len() {
                batches.resize_with(color + 1, || GraphColorBatch {
                    color: 0,
                    constraints: Vec::new(),
                });
                batches[color].color = color;
            }
            batches[color]
                .constraints
                .push(ColoredConstraintRef { kind, index, a, b });
        }

        let num_colors = batches.len();
        Self {
            batches,
            num_colors,
        }
    }
}

/// Builds a vertex-disjoint [`GraphColorSchedule`] from plain `(a, b)` constraint pairs.
#[must_use]
pub fn build_graph_colored_batches(constraints: &[(usize, usize)]) -> GraphColorSchedule {
    let tagged: Vec<_> = constraints
        .iter()
        .enumerate()
        .map(|(i, &(a, b))| (GarmentConstraintKind::Stretch, i, a, b))
        .collect();
    GraphColorSchedule::from_tagged_constraints(&tagged)
}

fn find_first_free_color(mask_a: &[u64], mask_b: &[u64]) -> usize {
    let words = mask_a.len().max(mask_b.len());
    for w in 0..words {
        let a = mask_a.get(w).copied().unwrap_or(0);
        let b = mask_b.get(w).copied().unwrap_or(0);
        let free = !(a | b);
        if free != 0 {
            return w * 64 + free.trailing_zeros() as usize;
        }
    }
    words * 64
}

fn mark_vertex_color(mask: &mut Vec<u64>, color: usize) {
    let word = color / 64;
    let bit = color % 64;
    if word >= mask.len() {
        mask.resize(word + 1, 0);
    }
    mask[word] |= 1_u64 << bit;
}

/// Output of [`cut_along_edge_path`] containing updated triangles and original-vertex map.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CutMeshResult {
    pub triangles: Vec<[u32; 3]>,
    /// For each vertex in the cut mesh, the original vertex index (`< vertex_count`) it is or copies.
    pub vertex_source: Vec<u32>,
}

/// Cuts a triangle mesh open along an edge `path` of vertices (inspired by `three-drape/src/cut.ts`).
///
/// Vertices along the path are duplicated: triangles on the left of the directed path get
/// the newly duplicated vertex indices, while triangles on the right retain the originals.
/// Interior path endpoints stay welded as cut tips unless they lie on a mesh boundary.
#[must_use]
pub fn cut_along_edge_path(
    vertex_count: usize,
    triangles: &[[u32; 3]],
    path: &[u32],
) -> CutMeshResult {
    let mut faces_of: Vec<Vec<usize>> = vec![Vec::new(); vertex_count];
    let mut faces_on: HashMap<(u32, u32), Vec<usize>> = HashMap::new();

    for (f, &tri) in triangles.iter().enumerate() {
        for k in 0..3 {
            let a = tri[k];
            let b = tri[(k + 1) % 3];
            if (a as usize) < vertex_count {
                faces_of[a as usize].push(f);
            }
            faces_on.entry(ordered_pair(a, b)).or_default().push(f);
        }
    }

    let runs = |f: usize, a: u32, b: u32| -> bool {
        let tri = triangles[f];
        (0..3).any(|k| tri[k] == a && tri[(k + 1) % 3] == b)
    };

    let mut cut_edges: HashSet<(u32, u32)> = HashSet::new();
    for win in path.windows(2) {
        let key = ordered_pair(win[0], win[1]);
        if faces_on.contains_key(&key) {
            cut_edges.insert(key);
        }
    }

    let on_border = |v: u32| -> bool {
        if (v as usize) >= vertex_count {
            return false;
        }
        faces_of[v as usize].iter().any(|&f| {
            let tri = triangles[f];
            (0..3).any(|k| {
                let a = tri[k];
                let b = tri[(k + 1) % 3];
                (a == v || b == v)
                    && faces_on
                        .get(&ordered_pair(a, b))
                        .is_none_or(|list| list.len() < 2)
            })
        })
    };

    let mut out = triangles.to_vec();
    let mut source: Vec<u32> = (0..vertex_count as u32).collect();
    let mut done: HashSet<u32> = HashSet::new();

    for (i, &v) in path.iter().enumerate() {
        if (v as usize) >= vertex_count || !done.insert(v) {
            continue;
        }
        let is_end = i == 0 || i + 1 == path.len();
        if is_end && !on_border(v) {
            continue;
        }

        let mut left: HashSet<usize> = HashSet::new();
        let mut queue: Vec<usize> = Vec::new();
        let mut seed = |a: u32, b: u32| {
            if let Some(list) = faces_on.get(&ordered_pair(a, b)) {
                for &f in list {
                    if runs(f, a, b) && left.insert(f) {
                        queue.push(f);
                    }
                }
            }
        };

        if i > 0 && cut_edges.contains(&ordered_pair(path[i - 1], v)) {
            seed(path[i - 1], v);
        }
        if i + 1 < path.len() && cut_edges.contains(&ordered_pair(v, path[i + 1])) {
            seed(v, path[i + 1]);
        }

        while let Some(f) = queue.pop() {
            for &w in &triangles[f] {
                if w == v || cut_edges.contains(&ordered_pair(v, w)) {
                    continue;
                }
                if let Some(others) = faces_on.get(&ordered_pair(v, w)) {
                    for &other in others {
                        if left.insert(other) {
                            queue.push(other);
                        }
                    }
                }
            }
        }

        let unique_incident: HashSet<usize> = faces_of[v as usize].iter().copied().collect();
        if left.is_empty() || left.len() == unique_incident.len() {
            continue;
        }

        let copy = source.len() as u32;
        source.push(v);
        for f in left {
            for slot in &mut out[f] {
                if *slot == v {
                    *slot = copy;
                }
            }
        }
    }

    CutMeshResult {
        triangles: out,
        vertex_source: source,
    }
}

/// Inserts a midpoint vertex `vertex_count + i` on each edge `edges[i] = [a, b]` and
/// splits incident triangles into two while preserving winding order (inspired by
/// `three-drape/src/cut.ts`).
#[must_use]
pub fn split_edges_for_cut(
    vertex_count: usize,
    triangles: &[[u32; 3]],
    edges: &[[u32; 2]],
) -> Vec<[u32; 3]> {
    let mut out = triangles.to_vec();
    for (i, &[a, b]) in edges.iter().enumerate() {
        let added = (vertex_count + i) as u32;
        let count = out.len();
        for f in 0..count {
            let tri = out[f];
            for k in 0..3 {
                let x = tri[k];
                let y = tri[(k + 1) % 3];
                let z = tri[(k + 2) % 3];
                if (x == a && y == b) || (x == b && y == a) {
                    out[f] = [x, added, z];
                    out.push([added, y, z]);
                    break;
                }
            }
        }
    }
    out
}

/// Stencil rank and render order entry for a single garment layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GarmentLayerEntry {
    pub garment_id: String,
    /// `0` = innermost garment, `count - 1` = outermost garment.
    pub layer_index: usize,
    /// 1-based stencil reference value (`GreaterEqualStencilFunc`).
    pub stencil_ref: u8,
    /// Draw order (outermost has lowest `render_order` so it renders first).
    pub render_order: i32,
}

/// Stencil-buffer multi-layer garment ordering metadata preventing inner garments from
/// poking through outer garments during rendering (inspired by `three-drape/src/layers.ts`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GarmentLayerOrder {
    pub entries: Vec<GarmentLayerEntry>,
    pub base_render_order: i32,
}

impl GarmentLayerOrder {
    /// Builds stencil ranks and render orders from an innermost-to-outermost list of garments.
    #[must_use]
    pub fn from_inner_to_outer(garment_ids: &[&str], base_render_order: i32) -> Self {
        let count = garment_ids.len();
        let entries = garment_ids
            .iter()
            .enumerate()
            .map(|(idx, &id)| {
                let rank = idx + 1;
                GarmentLayerEntry {
                    garment_id: id.to_string(),
                    layer_index: idx,
                    stencil_ref: rank.min(usize::from(u8::MAX)) as u8,
                    render_order: base_render_order + (count - rank) as i32,
                }
            })
            .collect();
        Self {
            entries,
            base_render_order,
        }
    }

    /// Looks up layering metadata for `garment_id`.
    #[must_use]
    pub fn entry(&self, garment_id: &str) -> Option<&GarmentLayerEntry> {
        self.entries.iter().find(|e| e.garment_id == garment_id)
    }

    /// Evaluates `GreaterEqual` stencil test (`stencil_ref >= buffer_stencil`).
    #[must_use]
    pub const fn stencil_passes(stencil_ref: u8, buffer_stencil: u8) -> bool {
        stencil_ref >= buffer_stencil
    }

    /// Returns entries sorted in draw sequence (ascending `render_order`, outermost first).
    #[must_use]
    pub fn draw_sequence(&self) -> Vec<&GarmentLayerEntry> {
        let mut seq: Vec<&GarmentLayerEntry> = self.entries.iter().collect();
        seq.sort_by_key(|e| e.render_order);
        seq
    }
}

/// Per-vertex extra collision margin (meters) for body/garment contact surfaces, e.g.
/// fingers, wrists, and collars (inspired by `three-drape/src/body.ts`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct VertexColliderMargin {
    pub margins: Vec<f32>,
    pub max_margin: f32,
}

impl VertexColliderMargin {
    /// Creates a margin table initialized to `default_margin` for `vertex_count` vertices.
    #[must_use]
    pub fn new(vertex_count: usize, default_margin: f32) -> Self {
        let m = default_margin.max(0.0);
        Self {
            margins: vec![m; vertex_count],
            max_margin: if vertex_count > 0 { m } else { 0.0 },
        }
    }

    /// Updates a single vertex's collider margin and refreshes `max_margin`.
    pub fn set_margin(&mut self, vertex_idx: usize, margin: f32) {
        if vertex_idx < self.margins.len() {
            self.margins[vertex_idx] = margin.max(0.0);
            self.recompute_max();
        }
    }

    /// Updates a region of vertex indices (e.g., fingers or wrists) to `margin`.
    pub fn set_region_margin(&mut self, indices: &[usize], margin: f32) {
        let m = margin.max(0.0);
        for &idx in indices {
            if idx < self.margins.len() {
                self.margins[idx] = m;
            }
        }
        self.recompute_max();
    }

    /// Recomputes and returns `max_margin`.
    pub fn recompute_max(&mut self) -> f32 {
        self.max_margin = self.margins.iter().copied().fold(0.0_f32, f32::max);
        self.max_margin
    }

    /// Returns the margin at `vertex_idx` (or `0.0` if out of bounds).
    #[must_use]
    pub fn margin_at(&self, vertex_idx: usize) -> f32 {
        self.margins.get(vertex_idx).copied().unwrap_or(0.0)
    }

    /// Interpolates per-vertex margins across a triangle using barycentric coordinates.
    #[must_use]
    pub fn triangle_barycentric_margin(&self, tri: [u32; 3], bary: Vec3) -> f32 {
        let m0 = self.margin_at(tri[0] as usize);
        let m1 = self.margin_at(tri[1] as usize);
        let m2 = self.margin_at(tri[2] as usize);
        m0 * bary.x + m1 * bary.y + m2 * bary.z
    }
}

/// A single quantized `i16` baked cloth frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BakedClothFrame {
    /// Dequantization scale: `delta_m = delta_i16 as f32 * scale`.
    pub scale: f32,
    /// Per-vertex quantized `[dx, dy, dz]` offsets relative to `reference_positions`.
    pub deltas: Vec<[i16; 3]>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn reference_positions_digest(reference_positions: &[Vec3]) -> String {
    let mut bytes = Vec::with_capacity(8 + reference_positions.len() * 12);
    bytes.extend_from_slice(&(reference_positions.len() as u64).to_le_bytes());
    for position in reference_positions {
        for value in [position.x, position.y, position.z] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    sha256_hex(&bytes)
}

fn frame_rate_digest(frame_rate: f32) -> String {
    sha256_hex(&frame_rate.to_le_bytes())
}

/// Producer and input digests recorded on a derived [`GarmentBakeCache`].
///
/// Every cache created by [`GarmentBakeCache::new`] carries this record: the
/// producer identity plus its SHA-256 digest, and the SHA-256 digests of the
/// inputs that define the cache (the rest positions and the frame rate).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheProvenance {
    /// Producer identity, for example `foreplay-persona@<version>`.
    pub producer: String,
    /// Lowercase SHA-256 hex digest of `producer`.
    pub producer_digest: String,
    /// Lowercase SHA-256 hex digests of the inputs used to build this cache.
    pub input_digests: Vec<String>,
}

impl Default for CacheProvenance {
    fn default() -> Self {
        Self {
            producer: String::new(),
            producer_digest: String::new(),
            input_digests: Vec::new(),
        }
    }
}

impl CacheProvenance {
    /// Builds a provenance record, deriving `producer_digest` from `producer`.
    #[must_use]
    pub fn new(producer: impl Into<String>, input_digests: Vec<String>) -> Self {
        let producer = producer.into();
        let producer_digest = sha256_hex(producer.as_bytes());
        Self {
            producer,
            producer_digest,
            input_digests,
        }
    }

    /// Whether a producer identity, its digest, and at least one input digest
    /// are present. Older JSON without provenance deserializes to an empty
    /// record and returns `false`.
    #[must_use]
    pub fn is_reported(&self) -> bool {
        !self.producer.is_empty()
            && self.producer_digest.len() == 64
            && !self.input_digests.is_empty()
    }
}

/// Quantized `i16` frame-delta cache for zero-cost runtime garment playback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GarmentBakeCache {
    /// Base rest positions of all garment vertices.
    pub reference_positions: Vec<Vec3>,
    /// Playback frame rate in frames per second.
    pub frame_rate: f32,
    /// Quantized frames.
    pub frames: Vec<BakedClothFrame>,
    /// Producer and input digests for this derived cache. JSON written before
    /// this field existed deserializes to an empty [`CacheProvenance`].
    #[serde(default)]
    pub provenance: CacheProvenance,
}

impl GarmentBakeCache {
    /// Creates an empty bake cache for a given reference mesh and frame rate.
    ///
    /// The cache records its producer (`foreplay-persona@<version>`) and the
    /// SHA-256 digests of its rest-position and frame-rate inputs.
    pub fn new(reference_positions: Vec<Vec3>, frame_rate: f32) -> Self {
        let frame_rate = frame_rate.max(1.0);
        let provenance = CacheProvenance::new(
            concat!("foreplay-persona@", env!("CARGO_PKG_VERSION")),
            vec![
                reference_positions_digest(&reference_positions),
                frame_rate_digest(frame_rate),
            ],
        );
        Self {
            reference_positions,
            frame_rate,
            frames: Vec::new(),
            provenance,
        }
    }

    /// Encodes a simulated frame as quantized `i16` deltas relative to `reference_positions`.
    ///
    /// # Panics
    /// Panics if `positions.len() != self.reference_positions.len()`.
    pub fn encode_frame(&mut self, positions: &[Vec3]) -> usize {
        assert_eq!(
            positions.len(),
            self.reference_positions.len(),
            "frame vertex count must match reference_positions"
        );

        let mut max_abs = 0.0_f32;
        for (&pos, &base) in positions.iter().zip(self.reference_positions.iter()) {
            let d = pos - base;
            max_abs = max_abs.max(d.x.abs()).max(d.y.abs()).max(d.z.abs());
        }

        let scale = if max_abs <= 1e-8 {
            0.0
        } else {
            max_abs / f32::from(i16::MAX)
        };
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };

        let deltas = positions
            .iter()
            .zip(self.reference_positions.iter())
            .map(|(&pos, &base)| {
                if scale == 0.0 {
                    [0, 0, 0]
                } else {
                    let d = pos - base;
                    [
                        (d.x * inv_scale)
                            .round()
                            .clamp(f32::from(i16::MIN), f32::from(i16::MAX))
                            as i16,
                        (d.y * inv_scale)
                            .round()
                            .clamp(f32::from(i16::MIN), f32::from(i16::MAX))
                            as i16,
                        (d.z * inv_scale)
                            .round()
                            .clamp(f32::from(i16::MIN), f32::from(i16::MAX))
                            as i16,
                    ]
                }
            })
            .collect();

        let index = self.frames.len();
        self.frames.push(BakedClothFrame { scale, deltas });
        index
    }

    /// Samples a baked frame into `out_positions`.
    ///
    /// # Panics
    /// Panics if `frame_index` is out of bounds or `out_positions.len() != self.reference_positions.len()`.
    pub fn sample_frame(&self, frame_index: usize, out_positions: &mut [Vec3]) {
        assert_eq!(
            out_positions.len(),
            self.reference_positions.len(),
            "output slice length must match reference_positions"
        );
        let frame = &self.frames[frame_index];
        for ((out, &base), &q) in out_positions
            .iter_mut()
            .zip(self.reference_positions.iter())
            .zip(frame.deltas.iter())
        {
            *out = base
                + Vec3::new(
                    f32::from(q[0]) * frame.scale,
                    f32::from(q[1]) * frame.scale,
                    f32::from(q[2]) * frame.scale,
                );
        }
    }
}

fn ordered_pair(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

fn stiffness_to_compliance(stiffness: f32, base_compliance: f32) -> f32 {
    let s = stiffness.clamp(0.0, 1.0);
    base_compliance + (1.0 - s) * 0.05
}

fn solve_single_distance_constraint(
    c: DistanceConstraint,
    particles: &mut [Vec3],
    inv_mass: &[f32],
    inv_dt2: f32,
) {
    let w_a = inv_mass[c.a];
    let w_b = inv_mass[c.b];
    let w_sum = w_a + w_b;
    if w_sum <= 1e-8 {
        return;
    }
    let delta = particles[c.a] - particles[c.b];
    let len = delta.length();
    if len <= 1e-7 {
        return;
    }
    let err = len - c.rest_length;
    let alpha = c.compliance * inv_dt2;
    let corr = -err / (w_sum + alpha);
    let dir = delta / len;
    if w_a > 0.0 {
        particles[c.a] += dir * (corr * w_a);
    }
    if w_b > 0.0 {
        particles[c.b] -= dir * (corr * w_b);
    }
}

fn solve_distance_constraints(
    constraints: &[DistanceConstraint],
    particles: &mut [Vec3],
    inv_mass: &[f32],
    inv_dt2: f32,
) {
    for &c in constraints {
        solve_single_distance_constraint(c, particles, inv_mass, inv_dt2);
    }
}

#[derive(Debug, Clone, Copy)]
struct PreparedCapsule {
    a: Vec3,
    ab: Vec3,
    inv_len_sq: f32,
    radius: f32,
    min: Vec3,
    max: Vec3,
}

impl PreparedCapsule {
    const EMPTY: Self = Self {
        a: Vec3::ZERO,
        ab: Vec3::ZERO,
        inv_len_sq: 0.0,
        radius: 0.0,
        min: Vec3::ZERO,
        max: Vec3::ZERO,
    };

    #[inline]
    fn from_raw(cap_a: Vec3, cap_b: Vec3, radius: f32, max_margin: f32) -> Option<Self> {
        if !cap_a.is_finite() || !cap_b.is_finite() || !radius.is_finite() || radius < 0.0 {
            return None;
        }
        let ab = cap_b - cap_a;
        let len_sq = ab.length_squared();
        let inv_len_sq = if len_sq > 1e-8 { 1.0 / len_sq } else { 0.0 };
        let pad = Vec3::splat(radius + max_margin);
        Some(Self {
            a: cap_a,
            ab,
            inv_len_sq,
            radius,
            min: cap_a.min(cap_b) - pad,
            max: cap_a.max(cap_b) + pad,
        })
    }
}

const INLINE_CAPSULE_CAP: usize = 32;

/// Pre-validated capsules with inflated AABBs for fast zero-alloc broadphase pre-culling.
struct PreparedCapsules {
    inline: [PreparedCapsule; INLINE_CAPSULE_CAP],
    inline_len: usize,
    overflow: Vec<PreparedCapsule>,
    all_min: Vec3,
    all_max: Vec3,
}

impl PreparedCapsules {
    fn new(body_capsules: &[(Vec3, Vec3, f32)], margins: &[f32]) -> Self {
        let mut max_margin = 0.0_f32;
        for &m in margins {
            if m.is_finite() && m > max_margin {
                max_margin = m;
            }
        }
        let mut inline = [PreparedCapsule::EMPTY; INLINE_CAPSULE_CAP];
        let mut inline_len = 0_usize;
        let mut overflow = Vec::new();
        let mut all_min = Vec3::splat(f32::INFINITY);
        let mut all_max = Vec3::splat(f32::NEG_INFINITY);

        for &(cap_a, cap_b, radius) in body_capsules {
            let Some(prep) = PreparedCapsule::from_raw(cap_a, cap_b, radius, max_margin) else {
                continue;
            };
            all_min = all_min.min(prep.min);
            all_max = all_max.max(prep.max);
            if inline_len < INLINE_CAPSULE_CAP && overflow.is_empty() {
                inline[inline_len] = prep;
                inline_len += 1;
            } else {
                if overflow.is_empty() {
                    overflow.reserve(body_capsules.len());
                    overflow.extend_from_slice(&inline[..inline_len]);
                    inline_len = 0;
                }
                overflow.push(prep);
            }
        }

        Self {
            inline,
            inline_len,
            overflow,
            all_min,
            all_max,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[PreparedCapsule] {
        if self.overflow.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.overflow
        }
    }

    fn project(&self, particles: &mut [Vec3], inv_mass: &[f32], margins: &[f32]) {
        let capsules = self.as_slice();
        if capsules.is_empty() {
            return;
        }
        let all_min = self.all_min;
        let all_max = self.all_max;

        for (i, pos) in particles.iter_mut().enumerate() {
            if inv_mass[i] <= 0.0 {
                continue;
            }
            let p = *pos;
            if p.x < all_min.x
                || p.x > all_max.x
                || p.y < all_min.y
                || p.y > all_max.y
                || p.z < all_min.z
                || p.z > all_max.z
            {
                continue;
            }
            let raw_extra = margins.get(i).copied().unwrap_or(0.0);
            let extra = if raw_extra.is_finite() {
                raw_extra.max(0.0)
            } else {
                0.0
            };
            let mut cur = p;
            for cap in capsules {
                if cur.x < cap.min.x
                    || cur.x > cap.max.x
                    || cur.y < cap.min.y
                    || cur.y > cap.max.y
                    || cur.z < cap.min.z
                    || cur.z > cap.max.z
                {
                    continue;
                }
                let eff_r = cap.radius + extra;
                let t = if cap.inv_len_sq > 0.0 {
                    ((cur - cap.a).dot(cap.ab) * cap.inv_len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let closest = cap.a + cap.ab * t;
                let delta = cur - closest;
                let dist_sq = delta.length_squared();
                if dist_sq < eff_r * eff_r {
                    let dist = dist_sq.sqrt();
                    let normal = if dist > 1e-6 { delta / dist } else { Vec3::Y };
                    cur = closest + normal * eff_r;
                }
            }
            *pos = cur;
        }
    }
}

#[cfg(test)]
fn project_capsules_legacy_naive(
    particles: &mut [Vec3],
    inv_mass: &[f32],
    margins: &[f32],
    body_capsules: &[(Vec3, Vec3, f32)],
) {
    for (i, pos) in particles.iter_mut().enumerate() {
        if inv_mass[i] <= 0.0 {
            continue;
        }
        let extra = margins.get(i).copied().unwrap_or(0.0);
        for &(cap_a, cap_b, radius) in body_capsules {
            let eff_r = radius + extra;
            let closest = closest_point_on_segment(*pos, cap_a, cap_b);
            let delta = *pos - closest;
            let dist_sq = delta.length_squared();
            if dist_sq < eff_r * eff_r {
                let dist = dist_sq.sqrt();
                let normal = if dist > 1e-6 { delta / dist } else { Vec3::Y };
                *pos = closest + normal * eff_r;
            }
        }
    }
}

#[cfg(test)]
fn closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-8 {
        return a;
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a + ab * t
}

/// Capsule collision primitive synthesized from anthropometric [`BodyMeasurements`]
/// for XPBD/GPU garment draping (Y-up, meters).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PersonaBodyCapsuleSpec {
    /// First capsule segment endpoint in body-local space (Y-up, meters).
    pub a: Vec3,
    /// Second capsule segment endpoint in body-local space (Y-up, meters).
    pub b: Vec3,
    /// Capsule collision radius in meters (`> 0.0`).
    pub radius: f32,
}

impl PersonaBodyCapsuleSpec {
    /// Returns `(a, b, radius)` compatible with [`GarmentDrapeSolver::step_xpbd`].
    #[inline]
    #[must_use]
    pub const fn as_tuple(&self) -> (Vec3, Vec3, f32) {
        (self.a, self.b, self.radius)
    }
}

impl From<PersonaBodyCapsuleSpec> for (Vec3, Vec3, f32) {
    #[inline]
    fn from(spec: PersonaBodyCapsuleSpec) -> Self {
        spec.as_tuple()
    }
}

/// Parametric 2D-to-3D garment pattern grader and body collision capsule synthesizer.
///
/// Scales 2D [`PatternPanel2D`] sewing patterns proportionally to anthropometric
/// [`BodyMeasurements`] (`chest_cm`, `waist_cm`, `hips_cm`, `inseam_cm`,
/// `shoulder_width_cm`, `height_cm`) and emits matching [`PersonaBodyCapsuleSpec`]
/// collision primitives.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ParametricPatternGrader {
    /// Reference measurements corresponding to the ungraded base pattern panels.
    pub reference: BodyMeasurements,
}

impl ParametricPatternGrader {
    /// Creates a grader relative to custom `reference` body measurements.
    #[must_use]
    pub const fn new(reference: BodyMeasurements) -> Self {
        Self { reference }
    }

    /// Grades 2D sewing `panels` to fit `body` relative to [`BodyMeasurements::default()`]
    /// and synthesizes the matching body collision capsules.
    #[must_use]
    pub fn grade_for_body(
        panels: &[PatternPanel2D],
        body: &BodyMeasurements,
    ) -> (Vec<PatternPanel2D>, Vec<PersonaBodyCapsuleSpec>) {
        Self::default().grade_from_reference(panels, body)
    }

    /// Grades 2D sewing `panels` from `self.reference` to `body` and synthesizes
    /// matching [`PersonaBodyCapsuleSpec`] collision primitives.
    #[must_use]
    pub fn grade_from_reference(
        &self,
        panels: &[PatternPanel2D],
        body: &BodyMeasurements,
    ) -> (Vec<PatternPanel2D>, Vec<PersonaBodyCapsuleSpec>) {
        let capsules = Self::synthesize_capsules(body);
        if panels.is_empty() {
            return (Vec::new(), capsules);
        }

        let scales = BodyGradeScales::from_measurements(&self.reference, body);
        let graded = panels
            .iter()
            .map(|panel| grade_single_panel(panel, &scales))
            .collect();

        (graded, capsules)
    }

    /// Synthesizes articulated non-zero body collision capsules (torso, head, thighs,
    /// shins, and arms) from `body` measurements in Y-up meters.
    #[must_use]
    pub fn synthesize_capsules(body: &BodyMeasurements) -> Vec<PersonaBodyCapsuleSpec> {
        let height_m = (sanitize_measurement(body.height_cm, 175.0).max(50.0)) * 0.01;
        let inseam_m =
            (sanitize_measurement(body.inseam_cm, 81.0) * 0.01).clamp(0.20, height_m * 0.72);
        let chest_m = sanitize_measurement(body.chest_cm, 96.0).max(30.0) * 0.01;
        let waist_m = sanitize_measurement(body.waist_cm, 80.0).max(30.0) * 0.01;
        let hips_m = sanitize_measurement(body.hips_cm, 96.0).max(30.0) * 0.01;
        let half_shoulder_m =
            (sanitize_measurement(body.shoulder_width_cm, 44.0).max(15.0) * 0.005).max(0.08);
        let arm_len_m = (sanitize_measurement(body.arm_length_cm, 61.0).max(20.0) * 0.01).max(0.20);

        let tau = std::f32::consts::TAU;
        let chest_r = (chest_m / tau).max(0.05);
        let waist_r = (waist_m / tau).max(0.045);
        let hips_r = (hips_m / tau).max(0.05);
        let head_r = (height_m * 0.058).clamp(0.05, 0.16);
        let thigh_r = (hips_r * 0.56).max(0.035);
        let calf_r = (hips_r * 0.38).max(0.025);
        let arm_r = (chest_r * 0.34).max(0.025);

        let upper_body_h = (height_m - inseam_m).max(0.30);
        let waist_y = inseam_m + upper_body_h * 0.30;
        let shoulder_y = inseam_m + upper_body_h * 0.65;
        let neck_base_y = inseam_m + upper_body_h * 0.72;
        let head_center_y = (height_m - head_r).max(neck_base_y + 0.05);

        let hip_x = (hips_r * 0.55).max(0.05);
        let knee_y = inseam_m * 0.52;
        let ankle_y = (inseam_m * 0.06).max(0.03);

        let wrist_x = half_shoulder_m + arm_len_m * 0.25;
        let wrist_y = (shoulder_y - arm_len_m * 0.90).max(ankle_y + 0.05);

        vec![
            // Lower torso (pelvis -> waist)
            PersonaBodyCapsuleSpec {
                a: Vec3::new(0.0, inseam_m, 0.0),
                b: Vec3::new(0.0, waist_y, 0.0),
                radius: 0.5 * (hips_r + waist_r),
            },
            // Upper torso (waist -> clavicle/shoulders)
            PersonaBodyCapsuleSpec {
                a: Vec3::new(0.0, inseam_m + upper_body_h * 0.28, 0.0),
                b: Vec3::new(0.0, inseam_m + upper_body_h * 0.68, 0.0),
                radius: chest_r.max(waist_r * 0.9),
            },
            // Head & neck
            PersonaBodyCapsuleSpec {
                a: Vec3::new(0.0, neck_base_y, 0.0),
                b: Vec3::new(0.0, head_center_y, 0.0),
                radius: head_r,
            },
            // Left & right thighs
            PersonaBodyCapsuleSpec {
                a: Vec3::new(-hip_x, inseam_m, 0.0),
                b: Vec3::new(-hip_x * 0.85, knee_y, 0.0),
                radius: thigh_r,
            },
            PersonaBodyCapsuleSpec {
                a: Vec3::new(hip_x, inseam_m, 0.0),
                b: Vec3::new(hip_x * 0.85, knee_y, 0.0),
                radius: thigh_r,
            },
            // Left & right shins
            PersonaBodyCapsuleSpec {
                a: Vec3::new(-hip_x * 0.85, knee_y, 0.0),
                b: Vec3::new(-hip_x * 0.80, ankle_y, 0.0),
                radius: calf_r,
            },
            PersonaBodyCapsuleSpec {
                a: Vec3::new(hip_x * 0.85, knee_y, 0.0),
                b: Vec3::new(hip_x * 0.80, ankle_y, 0.0),
                radius: calf_r,
            },
            // Left & right arms
            PersonaBodyCapsuleSpec {
                a: Vec3::new(-half_shoulder_m, shoulder_y, 0.0),
                b: Vec3::new(-wrist_x, wrist_y, 0.0),
                radius: arm_r,
            },
            PersonaBodyCapsuleSpec {
                a: Vec3::new(half_shoulder_m, shoulder_y, 0.0),
                b: Vec3::new(wrist_x, wrist_y, 0.0),
                radius: arm_r,
            },
        ]
    }

    /// Converts synthesized [`PersonaBodyCapsuleSpec`] values to `(a, b, radius)` tuples.
    #[must_use]
    pub fn capsules_as_tuples(capsules: &[PersonaBodyCapsuleSpec]) -> Vec<(Vec3, Vec3, f32)> {
        capsules
            .iter()
            .map(PersonaBodyCapsuleSpec::as_tuple)
            .collect()
    }
}

#[derive(Debug, Clone, Copy)]
struct BodyGradeScales {
    ref_height_m: f32,
    ref_inseam_m: f32,
    ref_half_shoulder_m: f32,
    height_scale: f32,
    chest_scale: f32,
    waist_scale: f32,
    hips_scale: f32,
    inseam_scale: f32,
    shoulder_scale: f32,
    arm_scale: f32,
}

impl BodyGradeScales {
    fn from_measurements(ref_m: &BodyMeasurements, body: &BodyMeasurements) -> Self {
        let ref_height_cm = sanitize_measurement(ref_m.height_cm, 175.0).max(50.0);
        let ref_chest_cm = sanitize_measurement(ref_m.chest_cm, 96.0).max(30.0);
        let ref_waist_cm = sanitize_measurement(ref_m.waist_cm, 80.0).max(30.0);
        let ref_hips_cm = sanitize_measurement(ref_m.hips_cm, 96.0).max(30.0);
        let ref_inseam_cm = sanitize_measurement(ref_m.inseam_cm, 81.0).max(20.0);
        let ref_shoulder_cm = sanitize_measurement(ref_m.shoulder_width_cm, 44.0).max(15.0);
        let ref_arm_cm = sanitize_measurement(ref_m.arm_length_cm, 61.0).max(20.0);

        let b_height = sanitize_measurement(body.height_cm, ref_height_cm).max(50.0);
        let b_chest = sanitize_measurement(body.chest_cm, ref_chest_cm).max(30.0);
        let b_waist = sanitize_measurement(body.waist_cm, ref_waist_cm).max(30.0);
        let b_hips = sanitize_measurement(body.hips_cm, ref_hips_cm).max(30.0);
        let b_inseam = sanitize_measurement(body.inseam_cm, ref_inseam_cm).max(20.0);
        let b_shoulder = sanitize_measurement(body.shoulder_width_cm, ref_shoulder_cm).max(15.0);
        let b_arm = sanitize_measurement(body.arm_length_cm, ref_arm_cm).max(20.0);

        Self {
            ref_height_m: ref_height_cm * 0.01,
            ref_inseam_m: ref_inseam_cm * 0.01,
            ref_half_shoulder_m: ref_shoulder_cm * 0.005,
            height_scale: (b_height / ref_height_cm).max(0.2),
            chest_scale: (b_chest / ref_chest_cm).max(0.2),
            waist_scale: (b_waist / ref_waist_cm).max(0.2),
            hips_scale: (b_hips / ref_hips_cm).max(0.2),
            inseam_scale: (b_inseam / ref_inseam_cm).max(0.2),
            shoulder_scale: (b_shoulder / ref_shoulder_cm).max(0.2),
            arm_scale: (b_arm / ref_arm_cm).max(0.2),
        }
    }
}

fn sanitize_measurement(value: f32, fallback: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

fn grade_single_panel(panel: &PatternPanel2D, s: &BodyGradeScales) -> PatternPanel2D {
    let mut out = panel.clone();
    if out.vertices_2d.is_empty() {
        return out;
    }

    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &v in &out.vertices_2d {
        min_y = min_y.min(v.y);
        max_y = max_y.max(v.y);
    }

    let name_lc = out.name.to_ascii_lowercase();
    let is_sleeve =
        name_lc.contains("sleeve") || name_lc.contains("arm") || name_lc.contains("cuff");
    let is_lower_body = name_lc.contains("pant")
        || name_lc.contains("trouser")
        || name_lc.contains("leg")
        || name_lc.contains("short")
        || name_lc.contains("skirt");

    // Panels positioned in canonical body space (Y-up meters, e.g. 0.0..1.75) vs
    // pattern-local space centered near Y=0 (max_y <= 0.75).
    let in_body_space = max_y > 0.75 && min_y >= -0.05;
    let span_y = (max_y - min_y).max(1e-4);

    let ref_upper = (s.ref_height_m - s.ref_inseam_m).max(0.20);
    let new_inseam_m = s.ref_inseam_m * s.inseam_scale;
    let new_top_y = s.ref_height_m * s.height_scale.max(s.inseam_scale * 0.65);
    let upper_span = (new_top_y - new_inseam_m).max(ref_upper * 0.35);
    let upper_scale = upper_span / ref_upper;

    for v in &mut out.vertices_2d {
        if is_sleeve && !in_body_space {
            let x_scale = 0.60 * s.chest_scale + 0.40 * s.shoulder_scale;
            let y_scale = 0.50 * s.arm_scale + 0.50 * s.height_scale;
            v.x *= x_scale;
            v.y *= y_scale;
            continue;
        }

        if in_body_space {
            let y_norm = (v.y / s.ref_height_m).clamp(0.0, 1.0);
            let x_scale = if is_sleeve {
                0.60 * s.chest_scale + 0.40 * s.shoulder_scale
            } else if y_norm <= 0.52 {
                s.hips_scale
            } else if y_norm <= 0.63 {
                let t = (y_norm - 0.52) / 0.11;
                s.hips_scale * (1.0 - t) + s.waist_scale * t
            } else if y_norm <= 0.77 {
                let t = (y_norm - 0.63) / 0.14;
                s.waist_scale * (1.0 - t) + s.chest_scale * t
            } else {
                let t_sh = ((y_norm - 0.77) / 0.08).clamp(0.0, 1.0);
                let lateral = (v.x.abs() / s.ref_half_shoulder_m.max(0.05)).clamp(0.0, 1.0);
                let sh_weight = 0.35 + 0.50 * lateral;
                let upper_mix = s.chest_scale * (1.0 - sh_weight) + s.shoulder_scale * sh_weight;
                s.chest_scale * (1.0 - t_sh) + upper_mix * t_sh
            };

            let graded_y = if v.y <= s.ref_inseam_m {
                v.y * s.inseam_scale
            } else {
                new_inseam_m + (v.y - s.ref_inseam_m) * upper_scale
            };

            v.x *= x_scale;
            v.y = graded_y;
        } else if is_lower_body {
            let t = ((v.y - min_y) / span_y).clamp(0.0, 1.0);
            let top_scale = 0.65 * s.hips_scale + 0.35 * s.waist_scale;
            let x_scale = s.hips_scale * (1.0 - t) + top_scale * t;
            let y_scale = 0.75 * s.inseam_scale + 0.25 * s.height_scale;
            v.x *= x_scale;
            v.y *= y_scale;
        } else {
            // Pattern-local torso / generic panel: waist at bottom -> chest -> shoulder at top.
            let t = ((v.y - min_y) / span_y).clamp(0.0, 1.0);
            let x_scale = if t <= 0.65 {
                let u = t / 0.65;
                s.waist_scale * (1.0 - u) + s.chest_scale * u
            } else {
                let u = (t - 0.65) / 0.35;
                let top_scale = 0.50 * s.chest_scale + 0.50 * s.shoulder_scale;
                s.chest_scale * (1.0 - u) + top_scale * u
            };
            let y_scale = 0.50 * s.height_scale + 0.50 * upper_scale;
            v.x *= x_scale;
            v.y *= y_scale;
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_quad_panel(name: &str) -> PatternPanel2D {
        PatternPanel2D {
            name: name.to_string(),
            vertices_2d: vec![
                Vec2::new(-0.2, 1.4),
                Vec2::new(0.2, 1.4),
                Vec2::new(0.2, 0.9),
                Vec2::new(-0.2, 0.9),
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            stretch_stiffness: 0.95,
            bend_stiffness: 0.5,
        }
    }

    #[test]
    fn pattern_sewing_pulls_seams_together() {
        let panels = vec![make_quad_panel("front"), make_quad_panel("back")];
        let seams = vec![
            SeamEdge {
                panel_a: 0,
                edge_a: [0, 3],
                panel_b: 1,
                edge_b: [0, 3],
            },
            SeamEdge {
                panel_a: 0,
                edge_a: [1, 2],
                panel_b: 1,
                edge_b: [1, 2],
            },
        ];

        let mut solver = GarmentDrapeSolver::from_patterns(&panels, &seams);
        let initial_gap = solver.seam_gap_rms();
        assert!(initial_gap > 0.2);

        // Pin top shoulder corners so the panels sew in place.
        solver.pin_particle(0);
        solver.pin_particle(1);

        for _ in 0..30 {
            solver.step_xpbd(1.0 / 60.0, 6, &[], Vec3::ZERO);
        }

        let final_gap = solver.seam_gap_rms();
        assert!(
            final_gap < 0.02,
            "expected seam gap to converge near zero, got {final_gap}"
        );
    }

    #[test]
    fn xpbd_drape_is_stable_with_gravity_and_capsule_collision() {
        let panels = vec![make_quad_panel("cape")];
        let mut solver = GarmentDrapeSolver::from_patterns(&panels, &[]);
        // Pin top-left corner only so the rest drapes onto the torso capsule.
        solver.pin_particle(0);

        let torso_capsule = (Vec3::new(0.0, 0.7, 0.0), Vec3::new(0.0, 1.45, 0.0), 0.18);
        let gravity = Vec3::new(0.0, -9.81, 0.0);

        for _ in 0..60 {
            solver.step_xpbd(1.0 / 60.0, 6, &[torso_capsule], gravity);
        }

        for (i, &p) in solver.particles.iter().enumerate() {
            assert!(p.is_finite(), "particle {i} became non-finite: {p:?}");
            if solver.inv_mass[i] > 0.0 {
                let closest = closest_point_on_segment(p, torso_capsule.0, torso_capsule.1);
                let dist = p.distance(closest);
                assert!(
                    dist + 1e-4 >= torso_capsule.2,
                    "particle {i} penetrated capsule: dist={dist} < radius={}",
                    torso_capsule.2
                );
            }
        }
    }

    #[test]
    fn bake_cache_round_trips_within_i16_precision() {
        let ref_pos = vec![
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.2, 1.2, -0.1),
            Vec3::new(-0.2, 0.8, 0.15),
        ];
        let mut cache = GarmentBakeCache::new(ref_pos.clone(), 60.0);

        let frame0 = ref_pos.clone();
        let frame1 = vec![
            Vec3::new(0.05, 0.92, 0.03),
            Vec3::new(0.18, 1.15, -0.22),
            Vec3::new(-0.24, 0.75, 0.19),
        ];

        let idx0 = cache.encode_frame(&frame0);
        let idx1 = cache.encode_frame(&frame1);
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);

        let mut out = vec![Vec3::ZERO; 3];
        cache.sample_frame(0, &mut out);
        assert_eq!(out, frame0);

        cache.sample_frame(1, &mut out);
        let scale = cache.frames[1].scale;
        for i in 0..3 {
            assert!(
                (out[i] - frame1[i]).length() <= scale * 2.0 + 1e-5,
                "frame 1 vertex {i} error too high: got {:?}, expected {:?}",
                out[i],
                frame1[i]
            );
        }
    }

    #[test]
    fn bake_cache_reports_producer_and_input_digests() {
        let ref_pos = vec![
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.2, 1.2, -0.1),
            Vec3::new(-0.2, 0.8, 0.15),
        ];
        let cache = GarmentBakeCache::new(ref_pos.clone(), 60.0);
        let provenance = &cache.provenance;
        assert_eq!(
            provenance.producer,
            concat!("foreplay-persona@", env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(
            provenance.producer_digest,
            sha256_hex(provenance.producer.as_bytes())
        );
        assert_eq!(provenance.producer_digest.len(), 64);
        assert_eq!(provenance.input_digests.len(), 2);
        assert_eq!(
            provenance.input_digests[0],
            reference_positions_digest(&ref_pos)
        );
        assert_eq!(provenance.input_digests[1], frame_rate_digest(60.0));
        assert!(provenance.is_reported());

        // Deterministic for the same inputs, and input-sensitive.
        let same = GarmentBakeCache::new(ref_pos.clone(), 60.0);
        assert_eq!(same.provenance, cache.provenance);
        let mut moved_positions = ref_pos.clone();
        moved_positions[0].x += 0.001;
        let moved = GarmentBakeCache::new(moved_positions, 60.0);
        assert_ne!(
            moved.provenance.input_digests[0],
            provenance.input_digests[0]
        );
        let rate = GarmentBakeCache::new(ref_pos, 120.0);
        assert_ne!(
            rate.provenance.input_digests[1],
            provenance.input_digests[1]
        );

        // JSON carries the provenance; older JSON without the field defaults to
        // an empty record instead of failing to deserialize.
        let json = serde_json::to_string(&cache).unwrap();
        let roundtrip: GarmentBakeCache = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, cache);
        let mut legacy: serde_json::Value = serde_json::from_str(&json).unwrap();
        legacy.as_object_mut().unwrap().remove("provenance");
        let legacy_cache: GarmentBakeCache = serde_json::from_value(legacy).unwrap();
        assert_eq!(legacy_cache.provenance, CacheProvenance::default());
        assert!(!legacy_cache.provenance.is_reported());
        assert_eq!(legacy_cache.reference_positions, cache.reference_positions);
    }

    #[test]
    fn graph_coloring_batches_have_disjoint_vertices() {
        let panels = vec![make_quad_panel("front"), make_quad_panel("back")];
        let seams = vec![SeamEdge {
            panel_a: 0,
            edge_a: [0, 3],
            panel_b: 1,
            edge_b: [0, 3],
        }];
        let mut solver = GarmentDrapeSolver::from_patterns(&panels, &seams);
        let schedule = solver.build_graph_colored_batches();
        assert!(schedule.num_colors >= 2);

        let mut total_constraints = 0_usize;
        for batch in &schedule.batches {
            let mut seen = HashSet::new();
            for cref in &batch.constraints {
                assert!(
                    seen.insert(cref.a),
                    "vertex {} appeared twice in color batch {}",
                    cref.a,
                    batch.color
                );
                assert!(
                    seen.insert(cref.b),
                    "vertex {} appeared twice in color batch {}",
                    cref.b,
                    batch.color
                );
                total_constraints += 1;
            }
        }
        assert_eq!(
            total_constraints,
            solver.stretch_constraints.len()
                + solver.seam_constraints.len()
                + solver.bend_constraints.len()
        );

        solver.pin_particle(0);
        solver.pin_particle(1);
        for _ in 0..20 {
            solver.step_xpbd_colored(1.0 / 60.0, 4, &[], Vec3::new(0.0, -9.81, 0.0), &schedule);
        }
        assert!(solver.seam_gap_rms() < 0.05);
    }

    #[test]
    fn topological_cut_doubles_left_side_and_splits_edges() {
        // 2x2 quad grid = 3x3 = 9 vertices, 8 triangles
        // 0 - 1 - 2
        // | / | / |
        // 3 - 4 - 5
        // | / | / |
        // 6 - 7 - 8
        let tris = vec![
            [0, 3, 1],
            [1, 3, 4],
            [1, 4, 2],
            [2, 4, 5],
            [3, 6, 4],
            [4, 6, 7],
            [4, 7, 5],
            [5, 7, 8],
        ];
        // Cut from top border vertex 1 down to interior vertex 4 (tip stays welded!)
        let cut = cut_along_edge_path(9, &tris, &[1, 4]);
        // Vertex 1 is on border -> doubled into vertex 9; vertex 4 is interior end -> NOT doubled
        assert_eq!(cut.vertex_source.len(), 10);
        assert_eq!(cut.vertex_source[9], 1);
        // Triangles on the left of 1 -> 4 (faces [1,4,2] and [0,3,1]/[1,3,4]? check orientation)
        assert!(cut.triangles.iter().flatten().any(|&v| v == 9));
        assert!(cut.triangles.iter().flatten().any(|&v| v == 1));
        assert!(!cut.triangles.iter().flatten().any(|&v| v > 9));

        // Edge splitting inserts midpoint vertex 9 on edge [1, 4] and turns 2 adjacent tris into 4
        let split = split_edges_for_cut(9, &tris, &[[1, 4]]);
        assert_eq!(split.len(), tris.len() + 2);
        assert!(split.iter().flatten().any(|&v| v == 9));
    }

    #[test]
    fn garment_layer_order_and_vertex_collider_margin() {
        let order = GarmentLayerOrder::from_inner_to_outer(&["undershirt", "shirt", "jacket"], 10);
        let seq = order.draw_sequence();
        // Outermost jacket draws first (render_order = 10, stencil_ref = 3)
        assert_eq!(seq[0].garment_id, "jacket");
        assert_eq!(seq[0].stencil_ref, 3);
        assert_eq!(seq[0].render_order, 10);
        // Innermost undershirt draws last (render_order = 12, stencil_ref = 1)
        assert_eq!(seq[2].garment_id, "undershirt");
        assert_eq!(seq[2].stencil_ref, 1);
        assert_eq!(seq[2].render_order, 12);

        // Where jacket wrote 3 to stencil buffer, shirt (2 >= 3 = false) is hidden
        assert!(!GarmentLayerOrder::stencil_passes(
            seq[1].stencil_ref,
            seq[0].stencil_ref
        ));
        assert!(GarmentLayerOrder::stencil_passes(seq[0].stencil_ref, 0));

        let mut margins = VertexColliderMargin::new(4, 0.005);
        margins.set_region_margin(&[2, 3], 0.025);
        assert!((margins.max_margin - 0.025).abs() < 1.0e-6);
        let bary_m = margins.triangle_barycentric_margin([0, 2, 3], Vec3::new(0.5, 0.25, 0.25));
        assert!((bary_m - 0.015).abs() < 1.0e-6);
    }

    fn panel_bounds(panel: &PatternPanel2D) -> (Vec2, Vec2) {
        let mut min_v = Vec2::splat(f32::INFINITY);
        let mut max_v = Vec2::splat(f32::NEG_INFINITY);
        for &v in &panel.vertices_2d {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        (min_v, max_v)
    }

    #[test]
    fn parametric_pattern_grader_scales_panels_and_synthesizes_valid_capsules() {
        let bodice = make_quad_panel("front_bodice");
        let trousers = PatternPanel2D {
            name: "trouser_front".to_string(),
            vertices_2d: vec![
                Vec2::new(-0.18, 0.88),
                Vec2::new(0.18, 0.88),
                Vec2::new(0.14, 0.08),
                Vec2::new(-0.14, 0.08),
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            stretch_stiffness: 0.9,
            bend_stiffness: 0.4,
        };
        let local_bodice = PatternPanel2D {
            name: "local_shirt".to_string(),
            vertices_2d: vec![
                Vec2::new(-0.20, 0.50),
                Vec2::new(0.20, 0.50),
                Vec2::new(0.18, 0.00),
                Vec2::new(-0.18, 0.00),
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            stretch_stiffness: 0.92,
            bend_stiffness: 0.45,
        };
        let base_panels = [bodice, trousers, local_bodice];

        let small_body = BodyMeasurements {
            height_cm: 160.0,
            chest_cm: 84.0,
            waist_cm: 68.0,
            hips_cm: 86.0,
            inseam_cm: 72.0,
            shoulder_width_cm: 39.0,
            arm_length_cm: 55.0,
        };
        let ref_body = BodyMeasurements::default();
        let large_body = BodyMeasurements {
            height_cm: 210.0,
            chest_cm: 120.0,
            waist_cm: 102.0,
            hips_cm: 118.0,
            inseam_cm: 98.0,
            shoulder_width_cm: 54.0,
            arm_length_cm: 73.0,
        };

        let (ref_graded, ref_capsules) =
            ParametricPatternGrader::grade_for_body(&base_panels, &ref_body);
        assert_eq!(ref_graded.len(), base_panels.len());
        for (g, b) in ref_graded.iter().zip(base_panels.iter()) {
            for (gv, bv) in g.vertices_2d.iter().zip(b.vertices_2d.iter()) {
                assert!(
                    gv.distance(*bv) < 1e-5,
                    "default body should match base panel"
                );
            }
        }

        let (small_graded, small_capsules) =
            ParametricPatternGrader::grade_for_body(&base_panels, &small_body);
        let (large_graded, large_capsules) =
            ParametricPatternGrader::grade_for_body(&base_panels, &large_body);

        for (i, ((small_p, ref_p), large_p)) in small_graded
            .iter()
            .zip(ref_graded.iter())
            .zip(large_graded.iter())
            .enumerate()
        {
            let (s_min, s_max) = panel_bounds(small_p);
            let (r_min, r_max) = panel_bounds(ref_p);
            let (l_min, l_max) = panel_bounds(large_p);

            let s_size = s_max - s_min;
            let r_size = r_max - r_min;
            let l_size = l_max - l_min;

            assert!(
                s_size.x < r_size.x && r_size.x < l_size.x,
                "panel {i} width must increase with larger body: small={}, ref={}, large={}",
                s_size.x,
                r_size.x,
                l_size.x
            );
            assert!(
                s_size.y < r_size.y && r_size.y < l_size.y,
                "panel {i} height must increase with larger body: small={}, ref={}, large={}",
                s_size.y,
                r_size.y,
                l_size.y
            );
        }

        // Verify all synthesized capsules are finite, non-zero radius, non-degenerate segments,
        // and scale with body size.
        assert!(!ref_capsules.is_empty());
        assert_eq!(small_capsules.len(), large_capsules.len());
        for (idx, cap) in large_capsules.iter().enumerate() {
            assert!(cap.a.is_finite() && cap.b.is_finite());
            assert!(cap.radius.is_finite() && cap.radius > 0.02);
            assert!(
                cap.a.distance(cap.b) > 0.05,
                "capsule {idx} should have non-zero segment length"
            );
            assert!(
                cap.radius > small_capsules[idx].radius,
                "capsule {idx} radius should scale up for larger body: small={}, large={}",
                small_capsules[idx].radius,
                cap.radius
            );
        }

        // Verify synthesized capsules plug directly into GarmentDrapeSolver without penetrations.
        let mut solver = GarmentDrapeSolver::from_patterns(&large_graded[..1], &[]);
        solver.pin_particle(0);
        let cap_tuples = ParametricPatternGrader::capsules_as_tuples(&large_capsules);
        for _ in 0..20 {
            solver.step_xpbd(1.0 / 60.0, 4, &cap_tuples, Vec3::new(0.0, -9.81, 0.0));
        }
        assert!(solver.particles.iter().all(|p| p.is_finite()));
    }

    #[test]
    fn parametric_pattern_grader_responds_to_individual_measurements() {
        let bodice = make_quad_panel("bodice");
        let trousers = PatternPanel2D {
            name: "trousers".to_string(),
            vertices_2d: vec![
                Vec2::new(-0.20, 0.80),
                Vec2::new(0.20, 0.80),
                Vec2::new(0.15, 0.10),
                Vec2::new(-0.15, 0.10),
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
            stretch_stiffness: 0.9,
            bend_stiffness: 0.4,
        };
        let base = BodyMeasurements::default();

        // Wider chest expands upper bodice width proportionally.
        let wider_chest = BodyMeasurements {
            chest_cm: base.chest_cm * 1.25,
            ..base
        };
        let (graded_chest, caps_chest) =
            ParametricPatternGrader::grade_for_body(std::slice::from_ref(&bodice), &wider_chest);
        let chest_width = graded_chest[0].vertices_2d[1].x - graded_chest[0].vertices_2d[0].x;
        let base_width = bodice.vertices_2d[1].x - bodice.vertices_2d[0].x;
        assert!(chest_width > base_width * 1.1);
        assert!(
            caps_chest[1].radius > ParametricPatternGrader::synthesize_capsules(&base)[1].radius
        );

        // Longer inseam expands trouser vertical span proportionally (`1.2x`).
        let longer_inseam = BodyMeasurements {
            inseam_cm: base.inseam_cm * 1.2,
            ..base
        };
        let (graded_leg, _) = ParametricPatternGrader::grade_for_body(
            std::slice::from_ref(&trousers),
            &longer_inseam,
        );
        let (_, max_g) = panel_bounds(&graded_leg[0]);
        let (min_g, _) = panel_bounds(&graded_leg[0]);
        let (_, max_b) = panel_bounds(&trousers);
        let (min_b, _) = panel_bounds(&trousers);
        assert!(((max_g.y - min_g.y) / (max_b.y - min_b.y) - 1.2).abs() < 1e-4);

        // Wider waist expands lower bodice hem (`y = 0.9`, `y_norm ~ 0.51` -> waist/hips transition).
        let wider_waist = BodyMeasurements {
            waist_cm: base.waist_cm * 1.3,
            hips_cm: base.hips_cm * 1.3,
            ..base
        };
        let (graded_waist, _) =
            ParametricPatternGrader::grade_for_body(std::slice::from_ref(&bodice), &wider_waist);
        let base_hem_w = bodice.vertices_2d[2].x - bodice.vertices_2d[3].x;
        let graded_hem_w = graded_waist[0].vertices_2d[2].x - graded_waist[0].vertices_2d[3].x;
        assert!((graded_hem_w / base_hem_w - 1.3).abs() < 1e-4);
    }

    #[test]
    fn step_xpbd_and_colored_reject_non_finite_dt_gravity_and_capsules() {
        let panel = make_quad_panel("nan_guard_bodice");
        let mut solver = GarmentDrapeSolver::from_patterns(&[panel], &[]);
        let schedule = solver.build_graph_colored_batches();
        let baseline = solver.particles.clone();

        let valid_cap = (Vec3::new(0.0, 0.9, 0.0), Vec3::new(0.0, 1.5, 0.0), 0.14);
        let poison_caps = [
            (Vec3::NAN, Vec3::ZERO, 0.2),
            (Vec3::ZERO, Vec3::splat(f32::INFINITY), 0.2),
            (Vec3::ZERO, Vec3::Y, f32::NAN),
            (Vec3::ZERO, Vec3::Y, -0.5),
            valid_cap,
        ];

        // Non-finite / non-positive dt and non-finite gravity must be complete no-ops.
        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.016, 1e-30] {
            solver.step_xpbd(bad_dt, 4, &[valid_cap], Vec3::new(0.0, -9.81, 0.0));
            assert_eq!(solver.particles, baseline, "step_xpbd mutated on bad_dt={bad_dt}");
            solver.step_xpbd_colored(bad_dt, 4, &[valid_cap], Vec3::new(0.0, -9.81, 0.0), &schedule);
            assert_eq!(
                solver.particles, baseline,
                "step_xpbd_colored mutated on bad_dt={bad_dt}"
            );
        }
        for bad_g in [
            Vec3::new(f32::NAN, -9.81, 0.0),
            Vec3::new(0.0, f32::NEG_INFINITY, 0.0),
        ] {
            solver.step_xpbd(1.0 / 60.0, 4, &[valid_cap], bad_g);
            assert_eq!(solver.particles, baseline);
            solver.step_xpbd_colored(1.0 / 60.0, 4, &[valid_cap], bad_g, &schedule);
            assert_eq!(solver.particles, baseline);
        }

        // Poison capsules must be skipped while the valid capsule still resolves cleanly.
        solver.step_xpbd(1.0 / 60.0, 4, &poison_caps, Vec3::new(0.0, -9.81, 0.0));
        assert!(solver.particles.iter().all(|p| p.is_finite()));
        solver.step_xpbd_colored(
            1.0 / 60.0,
            4,
            &poison_caps,
            Vec3::new(0.0, -9.81, 0.0),
            &schedule,
        );
        assert!(solver.particles.iter().all(|p| p.is_finite()));

        // Verify AABB pre-cull projection matches legacy naive projection to 1e-6.
        let mut p_fast = solver.particles.clone();
        let mut p_ref = solver.particles.clone();
        let capsules = ParametricPatternGrader::capsules_as_tuples(
            &ParametricPatternGrader::synthesize_capsules(&BodyMeasurements::default()),
        );
        let prepared = PreparedCapsules::new(&capsules, &solver.particle_margins);
        prepared.project(&mut p_fast, &solver.inv_mass, &solver.particle_margins);
        project_capsules_legacy_naive(&mut p_ref, &solver.inv_mass, &solver.particle_margins, &capsules);
        for (a, b) in p_fast.iter().zip(p_ref.iter()) {
            assert!(a.distance(*b) < 1e-6, "fast={a:?} ref={b:?}");
        }
    }

    #[test]
    #[ignore = "W14A moonshot --release microbenchmark"]
    fn bench_w14a_garment_cloth_capsule_collision() {
        use std::hint::black_box;
        use std::time::Instant;

        // Synthesize realistic 4,096-vertex garment mesh + full 14-capsule body collider.
        let n_verts = 4_096_usize;
        let base_particles: Vec<Vec3> = (0..n_verts)
            .map(|i| {
                let u = (i % 64) as f32 / 63.0;
                let v = (i / 64) as f32 / 63.0;
                let theta = u * std::f32::consts::TAU;
                let radius = 0.14 + 0.16 * (v * std::f32::consts::PI).sin();
                Vec3::new(radius * theta.cos(), 0.2 + v * 1.45, radius * theta.sin())
            })
            .collect();
        let inv_mass = vec![1.0_f32; n_verts];
        let margins = vec![0.005_f32; n_verts];
        let capsules = ParametricPatternGrader::capsules_as_tuples(
            &ParametricPatternGrader::synthesize_capsules(&BodyMeasurements::default()),
        );
        let rounds = 400_usize;

        let mut p_before = base_particles.clone();
        let t0 = Instant::now();
        for _ in 0..rounds {
            p_before.copy_from_slice(&base_particles);
            project_capsules_legacy_naive(
                black_box(&mut p_before),
                black_box(&inv_mass),
                black_box(&margins),
                black_box(&capsules),
            );
            black_box(p_before[0]);
        }
        let before_ns = t0.elapsed().as_nanos() as f64 / rounds as f64;

        let mut p_after = base_particles.clone();
        let t1 = Instant::now();
        let prepared = PreparedCapsules::new(&capsules, &margins);
        for _ in 0..rounds {
            p_after.copy_from_slice(&base_particles);
            prepared.project(
                black_box(&mut p_after),
                black_box(&inv_mass),
                black_box(&margins),
            );
            black_box(p_after[0]);
        }
        let after_ns = t1.elapsed().as_nanos() as f64 / rounds as f64;

        let max_err = p_before
            .iter()
            .zip(p_after.iter())
            .map(|(a, b)| a.distance(*b))
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-6, "collision drift max_err={max_err}");

        println!(
            "bench_w14a_garment_cloth_capsule_collision ({} verts x {} caps): BEFORE={:.1} us/pass, AFTER={:.1} us/pass, speedup={:.2}x, max_err={:.2e}",
            n_verts,
            capsules.len(),
            before_ns / 1_000.0,
            after_ns / 1_000.0,
            before_ns / after_ns.max(1.0),
            max_err,
        );
    }
}
