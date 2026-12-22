// SPDX-License-Identifier: MPL-2.0

//! Dedicated stranded-foam residue patch mesh for Surf Cove.
//!
//! [`ShoreSim::foam_residue`](super::rocky_shore_sim::ShoreSim::foam_residue)
//! is the single source of truth for dry-sand foam: `density()`, `age_s()` and
//! `is_stranded()` over the 120 x 80 (0.40 m) contact grid. This module turns
//! those stranded cells into a small, ground-hugging overlay mesh. It is NOT a
//! re-shade of the coarse water sheet: the previous naive attempt (alpha from
//! the water lattice) produced white cell/polygon outlines, so this path keeps
//! its own geometry.
//!
//! Each stranded cell contributes one soft-edged, irregular 9-vertex patch
//! (a centre plus an 8-point border ring). Every vertex samples the same sand
//! height the rendered beach uses — `terrain_height(x,z) + ShoreBed delta` — and
//! then lifts by 6–12 mm so the overlay neither z-fights the 0.10 m sand mesh
//! nor floats visibly. The fragment shader (kind [`RESIDUE_KIND`]) breaks the
//! patch with static world-space cellular lace and a border feather baked into
//! the vertex attributes; sparse cells stay thin threads, dense cells add
//! froth. Zero residue emits zero vertices, so a no-residue frame is bit-for-bit
//! the pre-residue render apart from the empty draw.
//!
//! Vertex layout (unchanged `TranslucentVertex`):
//! * `foam` = stranded density (0..=1) — gates lace/froth and opacity,
//! * `uv.x` = local border feather (1 at the patch centre, 0 on its rim),
//! * `uv.y` = residue age in seconds (the shader fades old lace after ~45 s).
//!
//! World-space lace comes from the fragment `world_pos.xz`, so the mesh needs no
//! texture coordinates for it. Nothing here mutates the foam field or its
//! ledger; the mesh is a read-only projection of `ShoreFoamField`.

use std::f32::consts::TAU;

use bevy_math::Vec3;
use foreplay_terrain::shore_contact::ShoreFoamField;

use super::types::TranslucentVertex;

/// `TranslucentVertex.kind` for stranded residue patches; `shade_translucent`
/// handles it with its own branch. Existing kinds (5 water, 6 spray, 11
/// breakers, ...) are untouched.
pub(super) const RESIDUE_KIND: u32 = 16;

/// Cells at or below this stranded density are not meshed. Matches the cutoff
/// `ShoreSim::stranded_foam_cells` reports with, so the receipt's patch
/// population lines up with the state diagnostic.
pub(super) const RESIDUE_MIN_DENSITY: f32 = 0.05;

/// Seconds at which old residue has thinned into more broken lace (mirrored in
/// the kind-16 branch of `shaders.wgsl`). Older residue visually breaks up even
/// before its density decays away.
pub(super) const RESIDUE_AGE_FADE_S: f32 = 45.0;

/// Height band above the sampled sand surface, in metres. Kept inside the
/// 6–12 mm band requested for the residue overlay.
pub(super) const RESIDUE_LIFT_MIN_M: f32 = 0.006;
pub(super) const RESIDUE_LIFT_MAX_M: f32 = 0.012;

/// One centre vertex + an 8-point ring around the patch perimeter.
const PATCH_VERTICES: usize = 9;
/// 8 fan triangles per patch.
const PATCH_INDICES: usize = 24;

/// Border ring parametrisation, in patch-local units (x right, z down, -1..1)
/// and in the order that makes the triangle fan face up.
const RING: [(f32, f32); 8] = [
    (-1.0, -1.0),
    (-1.0, 0.0),
    (-1.0, 1.0),
    (0.0, 1.0),
    (1.0, 1.0),
    (1.0, 0.0),
    (1.0, -1.0),
    (0.0, -1.0),
];

/// The transient residue mesh rebuilt every [`Study::sync`](super::rocky_shore)
/// from the current `ShoreFoamField`. Geometry and aggregate statistics are
/// both deterministic functions of the field and the sampled sand height.
#[derive(Clone, Debug, Default)]
pub(super) struct ResidueMesh {
    /// Patch vertices in the same study-local-offset space as the water mesh.
    pub vertices: Vec<TranslucentVertex>,
    /// Patch-local indices (base 0 per patch); [`Self::append_to`] rebases them.
    pub indices: Vec<u32>,
    /// Number of stranded cells that produced a patch.
    pub patches: usize,
    /// Projected XZ area actually covered by patch polygons (m²).
    pub area_m2: f64,
    /// Area weighted by stranded density (m²); a deterministic opacity proxy.
    pub density_area_m2: f64,
    /// Highest stranded density that was meshed.
    pub peak_density: f32,
}

impl ResidueMesh {
    pub(super) fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
        self.patches = 0;
        self.area_m2 = 0.0;
        self.density_area_m2 = 0.0;
        self.peak_density = 0.0;
    }

    pub(super) fn is_empty(&self) -> bool {
        self.patches == 0
    }

    /// Copy the rebuilt residue geometry onto the per-frame translucent mesh.
    /// Indices are rebased by the current vertex count, so the caller may
    /// rebuild/truncate other transient geometry without disturbing this region.
    pub(super) fn append_to(&self, vertices: &mut Vec<TranslucentVertex>, indices: &mut Vec<u32>) {
        if self.vertices.is_empty() {
            return;
        }
        let base = vertices.len() as u32;
        vertices.extend_from_slice(&self.vertices);
        indices.extend(self.indices.iter().map(|&index| index + base));
    }

    /// Deterministic receipt fields for the capture journal.
    pub(super) fn receipt(&self) -> serde_json::Value {
        serde_json::json!({
            "patches": self.patches,
            "vertices": self.vertices.len(),
            "indices": self.indices.len(),
            "area_m2": self.area_m2,
            "density_area_m2": self.density_area_m2,
            "peak_density": self.peak_density,
        })
    }
}

/// Rebuild the residue patch mesh from the stranded cells of `foam`.
///
/// * `cell_size` / `origin` are the contact grid's metres (0.40 m, [-24, -24]).
/// * `world_offset` is added to every position (Surf Cove's `SURF_COVE_POS`).
/// * `ground(x, z)` returns the local sand surface height the beach mesh uses
///   (`terrain_height + ShoreBed::sample_delta`), without any residue lift.
///
/// Pure and deterministic. The caller owns the buffers; this never touches the
/// foam field, the bed or the water solver.
pub(super) fn build_residue_mesh(
    foam: &ShoreFoamField,
    cell_size: f32,
    origin: [f32; 2],
    world_offset: Vec3,
    ground: &mut dyn FnMut(f32, f32) -> f32,
    out: &mut ResidueMesh,
) {
    out.clear();
    if !cell_size.is_finite() || cell_size <= 0.0 {
        return;
    }
    let width = foam.width();
    let height = foam.height();
    let density = foam.density();
    let age_s = foam.age_s();
    let stranded = foam.is_stranded();
    if width == 0
        || height == 0
        || density.len() != width * height
        || age_s.len() != density.len()
        || stranded.len() != density.len()
    {
        return;
    }

    let stranded_at = |column: isize, row: isize| -> bool {
        if column < 0 || row < 0 || column as usize >= width || row as usize >= height {
            return false;
        }
        let index = row as usize * width + column as usize;
        stranded[index] != 0 && density[index] > RESIDUE_MIN_DENSITY
    };

    let mut vertex = |position: Vec3, normal: Vec3, density: f32, feather: f32, age_s: f32| {
        TranslucentVertex {
            position: position.to_array(),
            kind: RESIDUE_KIND,
            normal: normal.to_array(),
            foam: density,
            uv: [feather, age_s],
        }
    };

    for row in 0..height {
        for column in 0..width {
            let index = row * width + column;
            let raw_density = density[index];
            if stranded[index] == 0
                || !raw_density.is_finite()
                || raw_density <= RESIDUE_MIN_DENSITY
            {
                continue;
            }
            let d = raw_density.clamp(0.0, 1.0);
            let cell_age = if age_s[index].is_finite() {
                age_s[index].max(0.0)
            } else {
                0.0
            };
            let age_norm = (cell_age / RESIDUE_AGE_FADE_S).clamp(0.0, 1.0);

            // How many of the 8 neighbouring cells also carry residue. Dense
            // clusters grow slightly larger patches so there is no visible
            // grid of isolated equal squares.
            let mut neighbours = 0_u32;
            for dz in -1_isize..=1 {
                for dx in -1_isize..=1 {
                    if dx == 0 && dz == 0 {
                        continue;
                    }
                    if stranded_at(column as isize + dx, row as isize + dz) {
                        neighbours += 1;
                    }
                }
            }
            let cluster = neighbours as f32 / 8.0;

            let h = |salt: u32| cell_hash(column, row, salt);

            // Centre jitter stays well inside the source cell.
            let cx = origin[0]
                + (column as f32 + 0.5 + (h(0) - 0.5) * 0.22) * cell_size;
            let cz = origin[1]
                + (row as f32 + 0.5 + (h(1) - 0.5) * 0.22) * cell_size;

            // Patch half-extent: sparse residue is smaller, dense clusters
            // overlap; older residue has dried toward a narrower residue.
            let half = cell_size
                * 0.5
                * (0.80 + 0.34 * d)
                * (1.0 + 0.10 * cluster)
                * (1.0 - 0.20 * age_norm);
            let extent_x = half * (0.86 + 0.28 * h(2));
            let extent_z = half * (0.86 + 0.28 * h(3));
            let angle = h(4) * TAU;
            let (sin, cos) = angle.sin_cos();

            // Ground normal once per patch, from the un-lifted sand surface.
            let eps = 0.045;
            let gx = ground(cx - eps, cz) - ground(cx + eps, cz);
            let gz = ground(cx, cz - eps) - ground(cx, cz + eps);
            let normal = Vec3::new(gx, 2.0 * eps, gz).normalize_or_zero();

            let base = out.vertices.len() as u32;

            // Centre: feather 1. Lift is biased slightly above the rim so the
            // patch has a whisper of thickness, still inside 6–12 mm.
            let centre_lift =
                RESIDUE_LIFT_MAX_M - 0.0015 - 0.0015 * h(5);
            let centre_y = ground(cx, cz) + centre_lift;
            out.vertices.push(vertex(
                Vec3::new(cx, centre_y, cz) + world_offset,
                normal,
                d,
                1.0,
                cell_age,
            ));

            // Border ring: feather 0 (alpha zero at the rim), irregular radial
            // stretch and a small tangential jitter break the square border.
            let mut ring_xz = [(0.0_f32, 0.0_f32); 8];
            for (i, &(lx, lz)) in RING.iter().enumerate() {
                let radial = 0.86 + 0.26 * h(10 + i as u32);
                let tangent = (h(20 + i as u32) - 0.5) * 0.16 * cell_size;
                let local_x = lx * extent_x * radial + (-lz) * tangent;
                let local_z = lz * extent_z * radial + lx * tangent;
                let wx = cx + local_x * cos - local_z * sin;
                let wz = cz + local_x * sin + local_z * cos;
                let lift = RESIDUE_LIFT_MIN_M
                    + (RESIDUE_LIFT_MAX_M - RESIDUE_LIFT_MIN_M) * h(30 + i as u32) * 0.92;
                let wy = ground(wx, wz) + lift;
                ring_xz[i] = (wx, wz);
                out.vertices.push(vertex(
                    Vec3::new(wx, wy, wz) + world_offset,
                    normal,
                    d,
                    0.0,
                    cell_age,
                ));
            }

            // 8 fan triangles: centre, ring[i], ring[i+1].
            for i in 0..8_u32 {
                let a = 1 + i;
                let b = 1 + (i + 1) % 8;
                out.indices.extend_from_slice(&[base, base + a, base + b]);
            }

            // Projected patch area (shoelace over the 8-point ring).
            let mut twice_area = 0.0_f64;
            for i in 0..8_usize {
                let (ax, az) = ring_xz[i];
                let (bx, bz) = ring_xz[(i + 1) % 8];
                twice_area += f64::from(ax) * f64::from(bz) - f64::from(bx) * f64::from(az);
            }
            let area = twice_area.abs() * 0.5;
            out.patches += 1;
            out.area_m2 += area;
            out.density_area_m2 += area * f64::from(d);
            out.peak_density = out.peak_density.max(d);
        }
    }
    debug_assert_eq!(out.vertices.len(), out.patches * PATCH_VERTICES);
    debug_assert_eq!(out.indices.len(), out.patches * PATCH_INDICES);
}

/// Deterministic per-cell hash in [0, 1): column, row and salt are mixed with a
/// fixed integer avalanche (the same generator family as `rocky_shore::unit`).
fn cell_hash(column: usize, row: usize, salt: u32) -> f32 {
    let mut x = (column as u32)
        .wrapping_mul(0x9E37_79B1)
        ^ (row as u32).wrapping_mul(0x85EB_CA6B)
        ^ salt.wrapping_mul(0xC2B2_AE35)
        ^ 0x27D4_EB2D;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    (x >> 8) as f32 / 16_777_216.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_terrain::shore_contact::ShoreFoamConfig;

    const CELL: f32 = 0.4;
    const ORIGIN: [f32; 2] = [-24.0, -24.0];

    fn field() -> ShoreFoamField {
        ShoreFoamField::new(120, 80, ShoreFoamConfig::default()).expect("foam fixture")
    }

    #[test]
    fn zero_residue_emits_no_geometry() {
        let foam = field();
        let mut mesh = ResidueMesh::default();
        let mut flat = |_: f32, _: f32| 0.0_f32;
        build_residue_mesh(&foam, CELL, ORIGIN, Vec3::ZERO, &mut flat, &mut mesh);
        assert!(mesh.is_empty());
        assert!(mesh.vertices.is_empty());
        assert!(mesh.indices.is_empty());
        assert_eq!(mesh.patches, 0);
        assert_eq!(mesh.area_m2, 0.0);
        assert_eq!(mesh.density_area_m2, 0.0);
        assert_eq!(mesh.peak_density, 0.0);

        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        mesh.append_to(&mut vertices, &mut indices);
        assert!(vertices.is_empty() && indices.is_empty());
    }

    #[test]
    fn stranded_cluster_builds_bounded_soft_patches() {
        let mut foam = field();
        let cells = [(60_usize, 60_usize), (61, 60), (60, 61), (61, 61), (62, 61)];
        for &(column, row) in &cells {
            foam.apply_foam_pulse(row * 120 + column, 0.55)
                .expect("pulse fixture");
        }
        // A non-stranded cell with no density must not produce a patch.
        let mut mesh = ResidueMesh::default();
        let mut ground = |x: f32, z: f32| 0.05 * x - 0.02 * z + 0.6;
        build_residue_mesh(
            &foam,
            CELL,
            ORIGIN,
            Vec3::new(0.0, 0.0, 0.0),
            &mut ground,
            &mut mesh,
        );

        assert_eq!(mesh.patches, cells.len());
        assert_eq!(mesh.vertices.len(), cells.len() * PATCH_VERTICES);
        assert_eq!(mesh.indices.len(), cells.len() * PATCH_INDICES);
        assert!(mesh.area_m2 > 0.0);
        assert!(mesh.density_area_m2 > 0.0);
        assert!(mesh.density_area_m2 <= mesh.area_m2 + 1e-9);
        assert!((mesh.peak_density - 0.55).abs() < 1e-6);

        // Everything is finite, inside the source cells plus the patch margin,
        // and lifted 6–12 mm above the sampled ground.
        let x_lo = ORIGIN[0] + 60.0 * CELL - 0.5 * CELL;
        let x_hi = ORIGIN[0] + 63.0 * CELL + 0.5 * CELL;
        let z_lo = ORIGIN[1] + 60.0 * CELL - 0.5 * CELL;
        let z_hi = ORIGIN[1] + 62.0 * CELL + 0.5 * CELL;
        for (i, vertex) in mesh.vertices.iter().enumerate() {
            assert!(vertex.position.iter().all(|value| value.is_finite()));
            assert!(vertex.normal.iter().all(|value| value.is_finite()));
            assert_eq!(vertex.kind, RESIDUE_KIND);
            assert!(vertex.foam > 0.0 && vertex.foam <= 1.0);
            if i % PATCH_VERTICES == 0 {
                assert_eq!(vertex.uv[0], 1.0);
            } else {
                assert_eq!(vertex.uv[0], 0.0);
            }

            let x = vertex.position[0];
            let z = vertex.position[2];
            let ground_y = 0.05 * x - 0.02 * z + 0.6;
            let lift = vertex.position[1] - ground_y;
            assert!(
                (RESIDUE_LIFT_MIN_M - 1e-5..=RESIDUE_LIFT_MAX_M + 1e-5).contains(&lift),
                "lift {lift} outside 6–12 mm band"
            );
            assert!(x > x_lo && x < x_hi && z > z_lo && z < z_hi);
        }
        // Centre vertices carry the full feather; ring vertices zero it.
        for patch in 0..mesh.patches {
            assert_eq!(mesh.vertices[patch * PATCH_VERTICES].uv[0], 1.0);
        }
        // Indices point only inside the built vertex array.
        assert!(mesh.indices.iter().all(|&i| (i as usize) < mesh.vertices.len()));
        // Per patch: a bounded size (never a whole-grid quad or a NaN area).
        assert!(mesh.area_m2 <= mesh.patches as f64 * 0.6_f64.powi(2));
        // Re-appending rebases indices, it does not mutate the cached mesh.
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        mesh.append_to(&mut vertices, &mut indices);
        assert_eq!(vertices.len(), mesh.vertices.len());
        assert_eq!(indices.len(), mesh.indices.len());
        assert!(indices.iter().all(|&i| (i as usize) < vertices.len()));
    }

    #[test]
    fn density_and_age_are_encoded_for_the_shader() {
        let mut foam = field();
        let index = 33 * 120 + 44;
        foam.apply_foam_pulse(index, 0.31).expect("pulse fixture");
        // Age the residue (dry step) so age_s is non-zero in the fixture.
        foam.apply(index, 1.0 / 60.0, false, 0.0)
            .expect("dry age step");
        let age = foam.age_s()[index];
        let density = foam.density()[index];
        assert!(age > 0.0 && density > RESIDUE_MIN_DENSITY);

        let mut mesh = ResidueMesh::default();
        build_residue_mesh(
            &foam,
            CELL,
            ORIGIN,
            Vec3::ZERO,
            &mut |_, _| 1.25,
            &mut mesh,
        );
        assert_eq!(mesh.patches, 1);
        for vertex in &mesh.vertices {
            assert!((vertex.foam - density).abs() < 1e-6);
            assert!((vertex.uv[1] - age).abs() < 1e-5);
            // Ground height 1.25 plus the 6–12 mm lift.
            assert!((1.2559..=1.2621).contains(&vertex.position[1]));
        }
    }

    #[test]
    fn wet_cells_and_sub_threshold_density_emit_nothing() {
        let mut foam = field();
        let index = 10 * 120 + 10;
        foam.apply_foam_pulse(index, 0.8).expect("pulse fixture");
        assert!(foam.is_stranded()[index] != 0);
        // A wet step resuspends the residue and clears the stranded flag.
        foam.apply(index, 1.0 / 60.0, true, 0.0)
            .expect("wet resuspend");
        assert_eq!(foam.is_stranded()[index], 0);
        let mut mesh = ResidueMesh::default();
        let mut flat = |_: f32, _: f32| 0.0_f32;
        build_residue_mesh(&foam, CELL, ORIGIN, Vec3::ZERO, &mut flat, &mut mesh);
        assert!(mesh.is_empty());

        // Stranded but below the emission threshold.
        let low = 12 * 120 + 12;
        foam.apply_foam_pulse(low, RESIDUE_MIN_DENSITY * 0.8)
            .expect("low pulse");
        assert!(foam.is_stranded()[low] != 0);
        assert!(foam.density()[low] <= RESIDUE_MIN_DENSITY);
        build_residue_mesh(&foam, CELL, ORIGIN, Vec3::ZERO, &mut flat, &mut mesh);
        assert!(mesh.is_empty());
    }

    #[test]
    fn live_sim_residue_projects_to_bounded_finite_patches() {
        use super::super::rocky_shore_sim::ShoreSim;
        let mut sim = ShoreSim::new(&[]).expect("empty-rock shore sim");
        for _ in 0..840 {
            sim.step();
        }
        let residue = sim.foam_residue();
        let stranded = residue.stranded_cells_above(RESIDUE_MIN_DENSITY);
        assert!(stranded > 0, "fixture expects stranded foam at tick 840");

        let mut mesh = ResidueMesh::default();
        let mut ground = |x: f32, z: f32| 0.15 * z + 0.0 * x;
        build_residue_mesh(
            residue,
            0.4,
            [-24.0, -24.0],
            Vec3::ZERO,
            &mut ground,
            &mut mesh,
        );
        assert_eq!(mesh.patches, stranded);
        assert!(mesh.patches <= 120 * 80);
        assert!(mesh.vertices.len() == mesh.patches * PATCH_VERTICES);
        assert!(mesh.area_m2.is_finite() && mesh.area_m2 > 0.0);
        assert!(mesh.density_area_m2 <= mesh.area_m2 + 1e-6);
        assert!(mesh.peak_density <= 1.0 && mesh.peak_density >= RESIDUE_MIN_DENSITY);
        for vertex in &mesh.vertices {
            assert!(vertex.position.iter().all(|value| value.is_finite()));
            assert!(vertex.position[0] >= -24.5 && vertex.position[0] <= 24.5);
            assert!(vertex.position[2] >= -24.5 && vertex.position[2] <= 8.5);
        }
    }
}
