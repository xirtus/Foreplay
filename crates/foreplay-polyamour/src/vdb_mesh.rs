// SPDX-License-Identifier: MPL-2.0
//! Error-bounded adaptive SDF → polygon conversion (`foreplay-polyamour::vdb_mesh`).
//!
//! Licensed under `MPL-2.0`. Original implementation.
//!
//! Pipeline:
//! 1. Dual surface extraction on the sparse narrow band: one vertex per sign-changing cell.
//!    Without `sharpen`, the vertex is the mass point of the edge crossings Newton-projected
//!    onto the trilinear zero level (smooth surfaces). With `sharpen`, it minimises the
//!    Hermite quadric `Σ (nᵢ·(x − pᵢ))²` (dual contouring) with a small pull toward the mass
//!    point, clamped to the cell, so box edges and corners are recovered.
//! 2. If `adaptivity > 0`, the fine mesh is re-meshed with the curvature/tolerance sizing
//!    rule from [`crate::remesh`] using `ε = adaptivity × voxel` as the chordal bound: flat
//!    regions get long edges, curved ones short, and sharp feature lines are preserved.
//!
//! Output is deterministic: cells are visited in sorted order and the remesher is
//! deterministic.

use crate::geo_detail::GeoDetail;
use crate::remesh::{RemeshSpec, remesh_triangles};
use crate::sparse_sdf::{BRICK_DIM, GpuSparseSdfTree};
use bevy_math::{Mat3, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Conversion policy for [`convert_vdb_adaptive`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshingPolicy {
    /// Iso level extracted (`0` = the zero set).
    pub iso: f32,
    /// Chordal error bound in voxel widths; `0` keeps the full-resolution dual mesh.
    pub adaptivity: f32,
    /// Place vertices with a Hermite (dual-contouring) quadric to recover sharp features.
    pub sharpen: bool,
    /// Dihedral angle above which an edge of the fine mesh is kept as a feature line.
    pub feature_angle_deg: f32,
}

impl Default for MeshingPolicy {
    fn default() -> Self {
        Self {
            iso: 0.0,
            adaptivity: 0.0,
            sharpen: false,
            feature_angle_deg: 40.0,
        }
    }
}

/// Receipt of a conversion.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshingReport {
    pub dual_triangles: usize,
    pub output_triangles: usize,
    pub output_points: usize,
    /// Declared bound on the distance from the output to the iso surface.
    pub declared_error_bound_m: f32,
    pub closed: bool,
    pub manifold: bool,
}

const CORNERS: [[i32; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];
const EDGES: [[usize; 2]; 12] = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    [0, 2],
    [1, 3],
    [4, 6],
    [5, 7],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

fn gradient(tree: &GpuSparseSdfTree, p: Vec3) -> Vec3 {
    let e = tree.voxel_size * 0.5;
    Vec3::new(
        tree.sample_trilinear(p + Vec3::X * e) - tree.sample_trilinear(p - Vec3::X * e),
        tree.sample_trilinear(p + Vec3::Y * e) - tree.sample_trilinear(p - Vec3::Y * e),
        tree.sample_trilinear(p + Vec3::Z * e) - tree.sample_trilinear(p - Vec3::Z * e),
    ) / (2.0 * e)
}

/// Dual mesh (positions + CCW triangles, outward normals) of the `iso` level.
pub fn dual_mesh(tree: &GpuSparseSdfTree, iso: f32, sharpen: bool) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let vs = tree.voxel_size;
    let mut cells: BTreeSet<[i32; 3]> = BTreeSet::new();
    let n = BRICK_DIM as i32;
    for &bc in &tree.brick_coords {
        for z in -1..n {
            for y in -1..n {
                for x in -1..n {
                    cells.insert([bc[0] * n + x, bc[1] * n + y, bc[2] * n + z]);
                }
            }
        }
    }
    let world = |v: [i32; 3]| tree.voxel_to_world(v);
    let mut vert: BTreeMap<[i32; 3], u32> = BTreeMap::new();
    let mut signs: BTreeMap<[i32; 3], [bool; 8]> = BTreeMap::new();
    let mut pos: Vec<Vec3> = Vec::new();
    for c in cells {
        let mut vals = [0.0f32; 8];
        let mut inside = [false; 8];
        let mut mask = 0u8;
        for (i, o) in CORNERS.iter().enumerate() {
            vals[i] = tree.sample_voxel([c[0] + o[0], c[1] + o[1], c[2] + o[2]]) - iso;
            inside[i] = vals[i] < 0.0;
            if inside[i] {
                mask |= 1 << i;
            }
        }
        if mask == 0 || mask == 255 {
            continue;
        }
        let mut pts: Vec<Vec3> = Vec::with_capacity(6);
        for &[a, b] in &EDGES {
            if inside[a] != inside[b] {
                let t = (vals[a] / (vals[a] - vals[b])).clamp(0.0, 1.0);
                let pa = world([
                    c[0] + CORNERS[a][0],
                    c[1] + CORNERS[a][1],
                    c[2] + CORNERS[a][2],
                ]);
                let pb = world([
                    c[0] + CORNERS[b][0],
                    c[1] + CORNERS[b][1],
                    c[2] + CORNERS[b][2],
                ]);
                pts.push(pa.lerp(pb, t));
            }
        }
        let mass = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
        let lo = world(c) - Vec3::splat(0.25 * vs);
        let hi = world([c[0] + 1, c[1] + 1, c[2] + 1]) + Vec3::splat(0.25 * vs);
        let p = if sharpen {
            let mut a = Mat3::from_diagonal(Vec3::splat(0.02));
            let mut rhs = Vec3::ZERO;
            for &q in &pts {
                let nrm = gradient(tree, q).normalize_or_zero();
                a += Mat3::from_cols(nrm * nrm.x, nrm * nrm.y, nrm * nrm.z);
                rhs += nrm * nrm.dot(q - mass);
            }
            let det = a.determinant();
            let x = if det.abs() > 1e-9 {
                mass + a.inverse() * rhs
            } else {
                mass
            };
            x.clamp(lo, hi)
        } else {
            let mut x = mass;
            for _ in 0..3 {
                let f = tree.sample_trilinear(x) - iso;
                let g = gradient(tree, x);
                let g2 = g.length_squared();
                if g2 < 1e-12 {
                    break;
                }
                x -= (g * (f / g2)).clamp_length_max(0.5 * vs);
            }
            x.clamp(lo, hi)
        };
        vert.insert(c, pos.len() as u32);
        signs.insert(c, inside);
        pos.push(p);
    }
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut emit = |q: [u32; 4], flip: bool, pos: &[Vec3]| {
        let q = if flip { [q[0], q[3], q[2], q[1]] } else { q };
        let d02 = pos[q[0] as usize].distance_squared(pos[q[2] as usize]);
        let d13 = pos[q[1] as usize].distance_squared(pos[q[3] as usize]);
        if d02 <= d13 {
            tris.push([q[0], q[1], q[2]]);
            tris.push([q[0], q[2], q[3]]);
        } else {
            tris.push([q[0], q[1], q[3]]);
            tris.push([q[1], q[2], q[3]]);
        }
    };
    for (&c, s) in &signs {
        // +X edge (corners 0→1): cells c, c−y, c−y−z, c−z
        let rings: [([usize; 2], [[i32; 3]; 4]); 3] = [
            (
                [0, 1],
                [
                    c,
                    [c[0], c[1] - 1, c[2]],
                    [c[0], c[1] - 1, c[2] - 1],
                    [c[0], c[1], c[2] - 1],
                ],
            ),
            (
                [0, 2],
                [
                    c,
                    [c[0], c[1], c[2] - 1],
                    [c[0] - 1, c[1], c[2] - 1],
                    [c[0] - 1, c[1], c[2]],
                ],
            ),
            (
                [0, 4],
                [
                    c,
                    [c[0] - 1, c[1], c[2]],
                    [c[0] - 1, c[1] - 1, c[2]],
                    [c[0], c[1] - 1, c[2]],
                ],
            ),
        ];
        for ([a, b], ring) in rings {
            if s[a] == s[b] {
                continue;
            }
            let ids: Option<Vec<u32>> = ring.iter().map(|r| vert.get(r).copied()).collect();
            if let Some(ids) = ids {
                // inside at the low corner: the face points along −axis
                emit([ids[0], ids[1], ids[2], ids[3]], s[a], &pos);
            }
        }
    }
    // orient outward: flip all if the signed volume is negative
    let vol: f32 = tris
        .iter()
        .map(|t| pos[t[0] as usize].dot(pos[t[1] as usize].cross(pos[t[2] as usize])))
        .sum();
    if vol < 0.0 {
        for t in &mut tris {
            t.swap(1, 2);
        }
    }
    (pos, tris)
}

/// Converts the SDF into polygons with an optional chordal error bound.
pub fn convert_vdb_adaptive(
    tree: &GpuSparseSdfTree,
    policy: &MeshingPolicy,
) -> (GeoDetail, MeshingReport) {
    let (pos, tris) = dual_mesh(tree, policy.iso, policy.sharpen);
    let vs = tree.voxel_size;
    let mut report = MeshingReport {
        dual_triangles: tris.len(),
        declared_error_bound_m: 0.25 * vs + tree.narrow_band_half_width / 127.0,
        ..Default::default()
    };
    let (out_pos, polys) = if policy.adaptivity > 0.0 && !tris.is_empty() {
        let eps = policy.adaptivity * vs;
        let spec = RemeshSpec {
            target_edge_m: 2.0 * vs,
            feature_angle_deg: policy.feature_angle_deg,
            error_bound_m: Some(eps),
            iterations: 5,
            ..Default::default()
        };
        let r = remesh_triangles(&pos, &tris, &[], &spec);
        report.declared_error_bound_m += eps;
        report.closed = r.report.closed_output;
        report.manifold = r.report.manifold_output;
        (r.positions, r.polygons)
    } else {
        let polys: Vec<Vec<u32>> = tris.iter().map(|t| t.to_vec()).collect();
        let mut e: Vec<(u32, u32)> = Vec::new();
        for t in &tris {
            for k in 0..3 {
                e.push((t[k], t[(k + 1) % 3]));
            }
        }
        e.sort_unstable();
        report.manifold = e.windows(2).all(|w| w[0] != w[1]);
        let mut und: Vec<(u32, u32)> = e.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
        und.sort_unstable();
        report.closed = und.chunks(2).all(|c| c.len() == 2 && c[0] == c[1]);
        (pos, polys)
    };
    let mut geo = GeoDetail::new();
    for p in &out_pos {
        geo.add_point(*p);
    }
    for p in &polys {
        geo.add_polygon(p, &[], None, 0, true);
    }
    geo.rebuild_edge_table();
    report.output_points = geo.point_count;
    report.output_triangles = polys.len();
    (geo, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn analytic_tree(vs: f32, ext: f32, f: impl Fn(Vec3) -> f32) -> GpuSparseSdfTree {
        let mut t = GpuSparseSdfTree::new(vs, 3.0);
        let n = (ext / vs).ceil() as i32;
        for z in -n..n {
            for y in -n..n {
                for x in -n..n {
                    let p = t.voxel_to_world([x, y, z]);
                    t.set_voxel([x, y, z], f(p));
                }
            }
        }
        t
    }

    fn box_sdf(p: Vec3, h: f32) -> f32 {
        let q = p.abs() - Vec3::splat(h);
        q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
    }

    #[test]
    fn adaptive_sphere_fewer_triangles_within_bound() {
        let tree = analytic_tree(0.04, 1.0, |p| p.length() - 0.7);
        let (fine, rf) = convert_vdb_adaptive(&tree, &MeshingPolicy::default());
        let (coarse, rc) = convert_vdb_adaptive(
            &tree,
            &MeshingPolicy {
                adaptivity: 0.25,
                ..Default::default()
            },
        );
        eprintln!(
            "dual {} tris, adaptive {} tris",
            rf.output_triangles, rc.output_triangles
        );
        assert!(rf.closed && rf.manifold, "{rf:?}");
        assert!(rc.closed && rc.manifold, "{rc:?}");
        assert!(
            rc.output_triangles * 2 < rf.output_triangles,
            "{} vs {}",
            rc.output_triangles,
            rf.output_triangles
        );
        // distance of output vertices, edge midpoints and centroids to the analytic sphere
        for (geo, rep) in [(&fine, &rf), (&coarse, &rc)] {
            let mut worst: f32 = 0.0;
            let tri = geo.to_triangulated_mesh();
            for t in tri.indices.chunks(3) {
                let a = tri.positions[t[0] as usize];
                let b = tri.positions[t[1] as usize];
                let c = tri.positions[t[2] as usize];
                for s in [a, (a + b) * 0.5, (a + b + c) / 3.0] {
                    worst = worst.max((s.length() - 0.7).abs());
                }
            }
            assert!(
                worst <= rep.declared_error_bound_m,
                "worst {worst} > {}",
                rep.declared_error_bound_m
            );
        }
    }

    #[test]
    fn sharpen_recovers_box_edges() {
        let tree = analytic_tree(0.05, 1.0, |p| box_sdf(p, 0.5));
        let (plain, _) = dual_mesh(&tree, 0.0, false);
        let (sharp, _) = dual_mesh(&tree, 0.0, true);
        // the vertex closest to the true corner (0.5, 0.5, 0.5)
        let best = |pos: &[Vec3]| {
            pos.iter()
                .map(|p| p.distance(Vec3::splat(0.5)))
                .fold(f32::INFINITY, f32::min)
        };
        // grid normals are blended across the corner cell, so the corner is recovered to about a
        // third of a voxel (plain dual vertices sit half a voxel inside)
        assert!(
            best(&sharp) < 0.35 * 0.05,
            "sharp corner err {}",
            best(&sharp)
        );
        assert!(best(&sharp) < best(&plain) * 0.7);
        let (geo, rep) = convert_vdb_adaptive(
            &tree,
            &MeshingPolicy {
                sharpen: true,
                adaptivity: 0.25,
                ..Default::default()
            },
        );
        assert!(rep.closed && rep.manifold, "{rep:?}");
        let (mn, mx) = geo.bounding_box();
        assert!((mx - Vec3::splat(0.5)).abs().max_element() < 0.01, "{mx}");
        assert!((mn + Vec3::splat(0.5)).abs().max_element() < 0.01, "{mn}");
    }

    #[test]
    fn adaptive_convert_is_deterministic() {
        let tree = analytic_tree(0.05, 1.0, |p| box_sdf(p, 0.45).max(-(p.length() - 0.55)));
        let policy = MeshingPolicy {
            sharpen: true,
            adaptivity: 0.3,
            ..Default::default()
        };
        let (a, _) = convert_vdb_adaptive(&tree, &policy);
        let (b, _) = convert_vdb_adaptive(&tree, &policy);
        assert_eq!(a, b);
    }
}
