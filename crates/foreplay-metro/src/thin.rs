// SPDX-License-Identifier: MPL-2.0
//! The same piece with fewer triangles, for shelves and for far away: edges are drawn together
//! where the surface stays within a given distance of where it was. The drawing together itself
//! is `foreplay_rail::thin`, which every train shares.

use bevy_math::{DVec3, Vec3};
use foreplay_polyamour::building_pieces::{PieceMesh, PieceVertex};
use foreplay_rail::model::Mesh;
use foreplay_rail::thin::Quick;

/// `m` with every surface within about `far` metres of where it was. Parts smaller than that
/// disappear. Edges sharper than 40 degrees stay sharp.
#[must_use]
pub fn thinned(m: &PieceMesh, far: f64) -> PieceMesh {
    let mesh = Mesh { points: m.vertices.iter().map(|v| Vec3::from(v.pos)).collect(), tris: m.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(), ..Mesh::default() };
    let Mesh { points: pts, tris, .. } = foreplay_rail::thin::thinned(&mesh, far);
    let mut around: Vec<Vec<u32>> = vec![Vec::new(); pts.len()];
    for (k, t) in tris.iter().enumerate() {
        t.iter().for_each(|i| around[*i as usize].push(k as u32));
    }
    // corners take the mean of the faces that meet there within 40 degrees
    let flat: Vec<DVec3> = tris.iter().map(|t| {
        let p = t.map(|i| pts[i as usize].as_dvec3());
        (p[1] - p[0]).cross(p[2] - p[0])
    }).collect();
    let mut out = PieceMesh::default();
    let mut seen: Quick<(u32, [i32; 3]), u32> = Quick::default();
    for (k, t) in tris.iter().enumerate() {
        let own = flat[k].normalize_or_zero();
        for i in t {
            let n = around[*i as usize].iter().map(|j| flat[*j as usize]).filter(|f| f.dot(own) > 0.766 * f.length()).sum::<DVec3>().normalize_or(own);
            let v = *seen.entry((*i, (n * 500.0).round().as_ivec3().to_array())).or_insert_with(|| {
                out.vertices.push(PieceVertex { pos: pts[*i as usize].to_array(), normal: n.as_vec3().to_array(), uv: [0.0; 2], edge: 0.3 });
                out.vertices.len() as u32 - 1
            });
            out.indices.push(v);
        }
    }
    out
}
