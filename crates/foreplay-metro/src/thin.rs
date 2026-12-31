// SPDX-License-Identifier: MPL-2.0
//! The same piece with fewer triangles, for shelves and for far away: edges are drawn together
//! where the surface stays within a given distance of where it was. The drawing together itself
//! is `foreplay_rail::thin`, which every train shares.

use bevy_math::{DVec3, Vec3};
use foreplay_polyamour::building_pieces::{PieceMesh, PieceVertex};
use foreplay_rail::model::Mesh;

/// `m` with every surface within about `far` metres of where it was. Parts smaller than that
/// disappear. Edges sharper than 40 degrees stay sharp.
#[must_use]
pub fn thinned(m: &PieceMesh, far: f64) -> PieceMesh {
    let mesh = Mesh {
        points: m.vertices.iter().map(|v| Vec3::from(v.pos)).collect(),
        tris: m.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
        ..Mesh::default()
    };
    let Mesh { points: pts, tris, .. } = foreplay_rail::thin::thinned(&mesh, far);
    if tris.is_empty() {
        return PieceMesh::default();
    }
    let n_pts = pts.len();
    let n_tris = tris.len();
    // 2-pass flat CSR adjacency: 2 contiguous allocations instead of one Vec per vertex.
    let mut counts = vec![0u32; n_pts];
    let mut flat: Vec<DVec3> = Vec::with_capacity(n_tris);
    let mut flat_unit: Vec<DVec3> = Vec::with_capacity(n_tris);
    for t in &tris {
        let p0 = pts[t[0] as usize].as_dvec3();
        let f = (pts[t[1] as usize].as_dvec3() - p0).cross(pts[t[2] as usize].as_dvec3() - p0);
        flat.push(f);
        flat_unit.push(f.normalize_or_zero());
        counts[t[0] as usize] += 1;
        counts[t[1] as usize] += 1;
        counts[t[2] as usize] += 1;
    }
    let mut offsets = Vec::with_capacity(n_pts + 1);
    let mut total = 0u32;
    offsets.push(0);
    for &c in &counts {
        total += c;
        offsets.push(total);
    }
    let mut cursor = offsets[..n_pts].to_vec();
    let mut adj = vec![0u32; total as usize];
    for (k, t) in tris.iter().enumerate() {
        let ku = k as u32;
        for &i in t {
            let slot = &mut cursor[i as usize];
            adj[*slot as usize] = ku;
            *slot += 1;
        }
    }
    // Corners take the mean of the faces that meet there within 40 degrees.
    // Per-vertex intrusive dedup list avoids HashMap hashing on every corner.
    let mut head = vec![u32::MAX; n_pts];
    let mut next_v: Vec<u32> = Vec::with_capacity(n_pts * 2);
    let mut qnorm: Vec<[i32; 3]> = Vec::with_capacity(n_pts * 2);
    let mut out = PieceMesh {
        vertices: Vec::with_capacity(n_pts * 2),
        indices: Vec::with_capacity(n_tris * 3),
    };
    for (k, t) in tris.iter().enumerate() {
        let own = flat_unit[k];
        for &i in t {
            let vi = i as usize;
            let start = offsets[vi] as usize;
            let end = offsets[vi + 1] as usize;
            let mut sum = DVec3::ZERO;
            for &j in &adj[start..end] {
                if flat_unit[j as usize].dot(own) > 0.766 {
                    sum += flat[j as usize];
                }
            }
            let n = sum.normalize_or(own);
            let qn = (n * 500.0).round().as_ivec3().to_array();
            let mut idx = head[vi];
            let mut found = u32::MAX;
            while idx != u32::MAX {
                if qnorm[idx as usize] == qn {
                    found = idx;
                    break;
                }
                idx = next_v[idx as usize];
            }
            if found == u32::MAX {
                found = out.vertices.len() as u32;
                out.vertices.push(PieceVertex {
                    pos: pts[vi].to_array(),
                    normal: n.as_vec3().to_array(),
                    uv: [0.0; 2],
                    edge: 0.3,
                });
                qnorm.push(qn);
                next_v.push(head[vi]);
                head[vi] = found;
            }
            out.indices.push(found);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csr_thin_preserves_sharp_box_corners_and_handles_empty() {
        assert!(thinned(&PieceMesh::default(), 0.01).indices.is_empty());
        let p = [
            [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
        ];
        let tris = [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ];
        let mut src = PieceMesh::default();
        for pos in p {
            src.vertices.push(PieceVertex { pos, normal: [0.0, 1.0, 0.0], uv: [0.0; 2], edge: 0.3 });
        }
        src.indices = tris.into_iter().flatten().collect();
        let out = thinned(&src, 0.005);
        assert_eq!(out.indices.len(), 36);
        assert_eq!(out.vertices.len(), 24);
        assert!(out.vertices.iter().all(|v| Vec3::from(v.normal).is_finite() && (Vec3::from(v.normal).length() - 1.0).abs() < 1e-2));
    }
}
