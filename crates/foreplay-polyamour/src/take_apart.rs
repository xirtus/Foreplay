// SPDX-License-Identifier: MPL-2.0
//! Taking a building apart into the pieces it is really made of (`foreplay-polyamour::take_apart`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Stage one of the shared step that makes any [`BuildingModel`] demolishable: a shape that holds
//! several separate parts glued into one mesh (a lattice girder of flanges and lacing bars, a roof
//! of zinc sheets) becomes one piece per part. Rules: `docs/design/demolish-anything.md`.

use crate::building_model::BuildingModel;
use crate::building_pieces::PieceMesh;
use crate::building_trim::join;
use bevy_math::{DMat3, DVec3};

/// How one shape fails to be a single closed solid that can break off on its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SolidFault {
    /// Edges used by one triangle only (holes in the skin), after welding points closer than 0.1 mm.
    pub open_edges: usize,
    /// Separate lumps of triangles in the one shape; more than 1 means several parts glued into a piece.
    pub lumps: usize,
}

/// Checks the finest level of a shape: is it one closed skin?
pub fn solid_fault(mesh: &PieceMesh) -> SolidFault {
    use std::collections::HashMap;
    let mut id: HashMap<[i64; 3], u32> = HashMap::new();
    let weld: Vec<u32> = mesh
        .vertices
        .iter()
        .map(|v| {
            let k = v.pos.map(|c| (f64::from(c) * 1e4).round() as i64);
            let n = id.len() as u32;
            *id.entry(k).or_insert(n)
        })
        .collect();
    let mut edges: HashMap<(u32, u32), i32> = HashMap::new();
    let mut parent: Vec<u32> = (0..id.len() as u32).collect();
    fn root(p: &mut [u32], mut a: u32) -> u32 {
        while p[a as usize] != a {
            p[a as usize] = p[p[a as usize] as usize];
            a = p[a as usize];
        }
        a
    }
    for t in mesh.indices.chunks_exact(3) {
        let w = [weld[t[0] as usize], weld[t[1] as usize], weld[t[2] as usize]];
        if w[0] == w[1] || w[1] == w[2] || w[0] == w[2] {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (w[k], w[(k + 1) % 3]);
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            parent[ra as usize] = rb;
        }
    }
    let open_edges = edges.values().filter(|&&n| n == 1).count();
    let mut used: Vec<bool> = vec![false; id.len()];
    for &(a, _) in edges.keys() {
        used[a as usize] = true;
    }
    let mut roots = std::collections::HashSet::new();
    for v in 0..id.len() as u32 {
        if used[v as usize] {
            roots.insert(root(&mut parent, v));
        }
    }
    SolidFault { open_edges, lumps: roots.len() }
}

/// Splits a mesh into its lumps: sets of triangles that share points (welded at 0.1 mm).
pub fn lumps(mesh: &PieceMesh) -> Vec<PieceMesh> {
    use std::collections::HashMap;
    let mut id: HashMap<[i64; 3], u32> = HashMap::new();
    let weld: Vec<u32> = mesh
        .vertices
        .iter()
        .map(|v| {
            let k = v.pos.map(|c| (f64::from(c) * 1e4).round() as i64);
            let n = id.len() as u32;
            *id.entry(k).or_insert(n)
        })
        .collect();
    let mut parent: Vec<u32> = (0..id.len() as u32).collect();
    fn root(p: &mut [u32], mut a: u32) -> u32 {
        while p[a as usize] != a {
            p[a as usize] = p[p[a as usize] as usize];
            a = p[a as usize];
        }
        a
    }
    for t in mesh.indices.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (root(&mut parent, weld[t[k] as usize]), root(&mut parent, weld[t[(k + 1) % 3] as usize]));
            parent[a as usize] = b;
        }
    }
    let mut group: HashMap<u32, usize> = HashMap::new();
    let mut out: Vec<(PieceMesh, HashMap<u32, u32>)> = Vec::new();
    for t in mesh.indices.chunks_exact(3) {
        let r = root(&mut parent, weld[t[0] as usize]);
        let g = *group.entry(r).or_insert_with(|| {
            out.push((PieceMesh::default(), HashMap::new()));
            out.len() - 1
        });
        let (m, map) = &mut out[g];
        for &i in t {
            let j = *map.entry(i).or_insert_with(|| {
                m.vertices.push(mesh.vertices[i as usize]);
                (m.vertices.len() - 1) as u32
            });
            m.indices.push(j);
        }
    }
    out.into_iter().map(|o| o.0).collect()
}

/// Rivet heads, bolts and other lumps less than 8 cm across stay on the biggest part of their
/// shape: they come away with the member they hold, not as pieces of their own.
fn keep_small_on_big(mut parts: Vec<PieceMesh>) -> Vec<PieceMesh> {
    let size = |m: &PieceMesh| {
        let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
        for v in &m.vertices {
            let p = DVec3::from(v.pos.map(f64::from));
            (lo, hi) = (lo.min(p), hi.max(p));
        }
        hi.distance(lo)
    };
    if parts.len() < 2 {
        return parts;
    }
    let sizes: Vec<f64> = parts.iter().map(size).collect();
    let big = (0..parts.len()).max_by(|&a, &b| sizes[a].total_cmp(&sizes[b])).unwrap_or(0);
    if sizes[big] < 0.08 {
        return parts;
    }
    let mut keep = Vec::new();
    let mut small = PieceMesh::default();
    for (i, p) in parts.drain(..).enumerate() {
        if i != big && sizes[i] < 0.08 {
            join(&mut small, &p);
        } else {
            keep.push((i == big, p));
        }
    }
    let mut out: Vec<PieceMesh> = Vec::new();
    for (is_big, mut p) in keep {
        if is_big {
            join(&mut p, &small);
        }
        out.push(p);
    }
    out
}

/// The same building taken apart: every shape that holds several separate parts glued into one
/// mesh (a lattice girder of flanges and lacing bars, a roof of zinc sheets) becomes one piece per
/// part, with the stuff, tint, load flag and storey of the piece it came from. Parts of the same
/// form share one shape. Only the finest level is kept: this is the near version, for breaking;
/// the far version stays the model as it was. Contacts are left empty: the parts they named are
/// gone, so recipes fill them again afterwards.
pub fn apart(m: &BuildingModel) -> BuildingModel {
    use std::collections::HashMap;
    let mut out = BuildingModel { storeys: m.storeys.clone(), ..Default::default() };
    // per source shape: its parts, each as (shape in `out`, offset of the part from the shape's frame)
    let mut parts: Vec<Option<Vec<(u32, DVec3)>>> = vec![None; m.shapes.len()];
    let mut same: HashMap<(u8, Vec<[i32; 3]>), u32> = HashMap::new();
    for p in &m.pieces {
        let si = p.shape as usize;
        if parts[si].is_none() {
            let shape = &m.shapes[si];
            let mut list = Vec::new();
            for mut part in keep_small_on_big(lumps(&shape.lods[0].mesh)) {
                let at = part.vertices.first().map_or(DVec3::ZERO, |v| DVec3::from(v.pos.map(f64::from)));
                let key: Vec<[i32; 3]> = part
                    .vertices
                    .iter()
                    .map(|v| {
                        let d = DVec3::from(v.pos.map(f64::from)) - at;
                        [(d.x * 2e3).round() as i32, (d.y * 2e3).round() as i32, (d.z * 2e3).round() as i32]
                    })
                    .collect();
                for v in &mut part.vertices {
                    v.pos = (DVec3::from(v.pos.map(f64::from)) - at).as_vec3().to_array();
                }
                let stuff = shape.stuff as u8;
                let id = *same.entry((stuff, key)).or_insert_with(|| out.shape(part, shape.stuff));
                list.push((id, at));
            }
            parts[si] = Some(list);
        }
        let turn = DMat3::from_cols(
            DVec3::new(f64::from(p.m[0][0]), f64::from(p.m[1][0]), f64::from(p.m[2][0])),
            DVec3::new(f64::from(p.m[0][1]), f64::from(p.m[1][1]), f64::from(p.m[2][1])),
            DVec3::new(f64::from(p.m[0][2]), f64::from(p.m[1][2]), f64::from(p.m[2][2])),
        );
        let base = DVec3::new(f64::from(p.m[0][3]), f64::from(p.m[1][3]), f64::from(p.m[2][3]));
        for &(id, at) in parts[si].as_ref().into_iter().flatten() {
            (out.tint, out.bears, out.storey) = (p.tint, p.bears, p.storey);
            let k = out.place(id, base + turn * at, turn, DVec3::ONE);
            out.pieces[k as usize].seed = p.seed;
        }
    }
    out
}

#[cfg(test)]
mod solid_audit {
    use super::*;
    use crate::landmark_set::SETS;
    use crate::building_model::Stuff;

    /// Lists, for each city building, how many pieces are open skins or glued lumps.
    #[test]
    #[ignore = "report: cargo test --release -p foreplay-polyamour solid_audit -- --ignored --nocapture"]
    fn report() {
        for (set, list) in SETS.iter().filter(|s| matches!(s.0, "London" | "Paris" | "Berlin")) {
            for l in *list {
                let light = (l.build)().expect(l.id);
                let m = apart(&light);
                let bearing = m.pieces.iter().filter(|p| p.bears).count();
                println!("{set} / {}: light {} pieces, apart {} pieces ({bearing} bearing), {} shapes", l.id, light.pieces.len(), m.pieces.len(), m.shapes.len());
                let faults: Vec<SolidFault> = m.shapes.iter().map(|s| solid_fault(&s.lods[0].mesh)).collect();
                let mut open = std::collections::BTreeMap::<String, (usize, usize, usize)>::new();
                for p in &m.pieces {
                    let f = faults[p.shape as usize];
                    let e = open.entry(format!("{:?}", m.shapes[p.shape as usize].stuff)).or_default();
                    e.0 += 1;
                    e.1 += usize::from(f.open_edges > 0);
                    e.2 += usize::from(f.lumps > 1);
                }
                for (s, (n, o, g)) in open {
                    if o + g > 0 {
                        println!("    {s:<12} {n:>6} pieces, {o:>6} open, {g:>6} glued");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod open_report {
    use super::*;
    #[test]
    #[ignore = "diagnostic"]
    fn which_are_open() {
        for l in crate::landmark_set::SETS.iter().filter(|s| matches!(s.0, "London" | "Paris" | "Berlin")).flat_map(|s| s.1.iter()) {
            let m = apart(&(l.build)().unwrap());
            let mut seen = std::collections::BTreeMap::<(String, usize, usize), usize>::new();
            for p in &m.pieces {
                let s = &m.shapes[p.shape as usize];
                let f = solid_fault(&s.lods[0].mesh);
                if f.open_edges > 0 {
                    *seen.entry((format!("{:?}", s.stuff), s.lods[0].mesh.vertices.len(), f.open_edges)).or_default() += 1;
                }
            }
            let mut v: Vec<_> = seen.into_iter().collect();
            v.sort_by_key(|e| std::cmp::Reverse(e.1));
            println!("{}: {:?}", l.id, &v[..v.len().min(6)]);
        }
    }
}
