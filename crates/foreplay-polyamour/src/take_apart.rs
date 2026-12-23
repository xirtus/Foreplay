// SPDX-License-Identifier: MPL-2.0
//! Taking a building apart into the pieces it is really made of (`foreplay-polyamour::take_apart`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Stage one of the shared step that makes any [`BuildingModel`] demolishable: a shape that holds
//! several separate parts glued into one mesh (a lattice girder of flanges and lacing bars, a roof
//! of zinc sheets) becomes one piece per part. Stage two, [`cut`], takes what is still too large
//! for a real piece (a solid wall, a pier, a painted dome) apart into courses of blocks. Rules: `docs/design/demolish-anything.md`.

mod masonry;

pub(crate) use masonry::Shell;
pub use masonry::{Block, Blocks, cut, is_closed};

use crate::building_model::{BuildingModel, Stuff};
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
        let w = [
            weld[t[0] as usize],
            weld[t[1] as usize],
            weld[t[2] as usize],
        ];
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
    SolidFault {
        open_edges,
        lumps: roots.len(),
    }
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
            let (a, b) = (
                root(&mut parent, weld[t[k] as usize]),
                root(&mut parent, weld[t[(k + 1) % 3] as usize]),
            );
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

/// Thickness given to a part that is only a sheet (a pane drawn as one face): float glass.
const SHEET: f64 = 0.008;

/// Closes the skin of one part, so that it holds a volume. Open rims (the ends of a tube, the
/// foot of a rivet head) get a cap fanned from their middle; a part that is only a sheet gets the
/// thickness of float glass behind it. A part that is already closed comes back as it was.
pub fn close(mesh: PieceMesh) -> PieceMesh {
    use std::collections::{HashMap, HashSet};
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
    // one vertex index per welded point, to build caps from
    let mut at = vec![0u32; id.len()];
    for (i, &w) in weld.iter().enumerate() {
        at[w as usize] = i as u32;
    }
    let mut directed: HashSet<(u32, u32)> = HashSet::new();
    for t in mesh.indices.chunks_exact(3) {
        for k in 0..3 {
            directed.insert((weld[t[k] as usize], weld[t[(k + 1) % 3] as usize]));
        }
    }
    let mut rim: Vec<(u32, u32)> = directed
        .iter()
        .copied()
        .filter(|&(a, b)| a != b && !directed.contains(&(b, a)))
        .collect();
    // a set gives its members in another order each time; the same mesh must close the same way
    rim.sort_unstable();
    if rim.is_empty() {
        return mesh;
    }
    let pos = |w: u32| DVec3::from(mesh.vertices[at[w as usize] as usize].pos.map(f64::from));
    let mut out = mesh.clone();
    let push = |m: &mut PieceMesh, p: DVec3, n: DVec3| {
        m.vertices.push(crate::building_pieces::PieceVertex {
            pos: p.as_vec3().to_array(),
            normal: n.as_vec3().to_array(),
            uv: [0.0, 0.0],
            edge: 1.0,
        });
        (m.vertices.len() - 1) as u32
    };
    let sheet = rim.len() * 2 >= directed.len();
    if sheet {
        // a sheet: a back face SHEET behind, the same triangles turned round, and a strip round the rim
        let n0 = mesh.vertices.len() as u32;
        for v in &mesh.vertices {
            let n = DVec3::from(v.normal.map(f64::from)).normalize_or(DVec3::Y);
            let p = DVec3::from(v.pos.map(f64::from)) - n * SHEET;
            push(&mut out, p, -n);
        }
        for t in mesh.indices.chunks_exact(3) {
            out.indices.extend([t[0] + n0, t[2] + n0, t[1] + n0]);
        }
        for &(a, b) in &rim {
            let (ia, ib) = (at[a as usize], at[b as usize]);
            let side = (pos(b) - pos(a))
                .cross(DVec3::from(
                    mesh.vertices[ia as usize].normal.map(f64::from),
                ))
                .normalize_or(DVec3::X);
            let back = |m: &PieceMesh, i: u32| {
                DVec3::from(m.vertices[(i + n0) as usize].pos.map(f64::from))
            };
            let (ba, bb) = (back(&out, ia), back(&out, ib));
            let q = [
                push(&mut out, pos(a), side),
                push(&mut out, pos(b), side),
                push(&mut out, bb, side),
                push(&mut out, ba, side),
            ];
            // front a->b is used by the face; the strip runs b->a on the front, a'->b' on the back
            out.indices.extend([q[1], q[0], q[3], q[1], q[3], q[2]]);
        }
        return out;
    }
    // rims: follow the open edges into loops and fan each from its middle
    let mut next: HashMap<u32, u32> = HashMap::new();
    for &(a, b) in &rim {
        next.insert(b, a); // the cap runs the other way round
    }
    let mut done: HashSet<u32> = HashSet::new();
    for &(start, _) in &rim {
        if done.contains(&start) {
            continue;
        }
        let mut ring = vec![start];
        done.insert(start);
        let mut c = start;
        while let Some(&n) = next.get(&c) {
            if n == start || !done.insert(n) {
                break;
            }
            ring.push(n);
            c = n;
        }
        if ring.len() < 3 {
            continue;
        }
        let mid = ring.iter().map(|&w| pos(w)).sum::<DVec3>() / ring.len() as f64;
        let mut nrm = DVec3::ZERO;
        for i in 0..ring.len() {
            nrm += (pos(ring[i]) - mid).cross(pos(ring[(i + 1) % ring.len()]) - mid);
        }
        let nrm = nrm.normalize_or(DVec3::Y);
        let base = out.vertices.len() as u32;
        let cm = push(&mut out, mid, nrm);
        for &w in &ring {
            push(&mut out, pos(w), nrm);
        }
        let k = ring.len() as u32;
        for i in 0..k {
            out.indices
                .extend([cm, base + 1 + i, base + 1 + (i + 1) % k]);
        }
    }
    out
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
    let big = (0..parts.len())
        .max_by(|&a, &b| sizes[a].total_cmp(&sizes[b]))
        .unwrap_or(0);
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
    apart_but(m, |_| false)
}

/// Like [`apart`], but shapes of a stuff that `glued` picks stay one piece each (closed all the
/// same): the glazing bars of one roof slope are one sash, a course of slates one strip.
pub fn apart_but(m: &BuildingModel, glued: impl Fn(Stuff) -> bool) -> BuildingModel {
    apart_with(m, glued, 0.0)
}

/// Cross-section of a closed part: its volume over its longest extent, in square metres.
fn section(m: &PieceMesh) -> f64 {
    let p = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
    let v: f64 = m
        .indices
        .chunks_exact(3)
        .map(|t| p(t[0]).dot(p(t[1]).cross(p(t[2]))) / 6.0)
        .sum();
    let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
    for q in &m.vertices {
        let q = DVec3::from(q.pos.map(f64::from));
        (lo, hi) = (lo.min(q), hi.max(q));
    }
    v.abs() / (hi - lo).max_element().max(1e-3)
}

/// Like [`apart_but`]; besides, in a lattice taken apart, the light bracing hangs on the main
/// members instead of carrying load: a part whose cross-section is less than `bracing` times the
/// biggest one of the same assembly gets `bears` false (lacing bars, sub-struts, ornament rings).
/// `bracing` 0 keeps every part's load flag as it was.
pub fn apart_with(m: &BuildingModel, glued: impl Fn(Stuff) -> bool, bracing: f64) -> BuildingModel {
    use std::collections::HashMap;
    let mut out = BuildingModel {
        storeys: m.storeys.clone(),
        ..Default::default()
    };
    // per source shape: its parts, each as (shape in `out`, offset of the part from the shape's frame)
    let mut parts: Vec<Option<Vec<(u32, DVec3, bool)>>> = vec![None; m.shapes.len()];
    let mut same: HashMap<(u8, Vec<[i32; 3]>), u32> = HashMap::new();
    for p in &m.pieces {
        let si = p.shape as usize;
        if parts[si].is_none() {
            let shape = &m.shapes[si];
            let mut list = Vec::new();
            let split: Vec<PieceMesh> = lumps(&shape.lods[0].mesh).into_iter().map(close).collect();
            let split = if glued(shape.stuff) {
                let mut one = PieceMesh::default();
                for p in &split {
                    join(&mut one, p);
                }
                vec![one]
            } else {
                keep_small_on_big(split)
            };
            let sections: Vec<f64> = split.iter().map(section).collect();
            let main = sections.iter().copied().fold(0.0, f64::max);
            for (mut part, a) in split.into_iter().zip(sections) {
                let carries = a >= bracing * main;
                let at = part
                    .vertices
                    .first()
                    .map_or(DVec3::ZERO, |v| DVec3::from(v.pos.map(f64::from)));
                let key: Vec<[i32; 3]> = part
                    .vertices
                    .iter()
                    .map(|v| {
                        let d = DVec3::from(v.pos.map(f64::from)) - at;
                        [
                            (d.x * 2e3).round() as i32,
                            (d.y * 2e3).round() as i32,
                            (d.z * 2e3).round() as i32,
                        ]
                    })
                    .collect();
                for v in &mut part.vertices {
                    v.pos = (DVec3::from(v.pos.map(f64::from)) - at)
                        .as_vec3()
                        .to_array();
                }
                let stuff = shape.stuff as u8;
                let id = *same
                    .entry((stuff, key))
                    .or_insert_with(|| out.shape(part, shape.stuff));
                list.push((id, at, carries));
            }
            parts[si] = Some(list);
        }
        let turn = DMat3::from_cols(
            DVec3::new(
                f64::from(p.m[0][0]),
                f64::from(p.m[1][0]),
                f64::from(p.m[2][0]),
            ),
            DVec3::new(
                f64::from(p.m[0][1]),
                f64::from(p.m[1][1]),
                f64::from(p.m[2][1]),
            ),
            DVec3::new(
                f64::from(p.m[0][2]),
                f64::from(p.m[1][2]),
                f64::from(p.m[2][2]),
            ),
        );
        let base = DVec3::new(
            f64::from(p.m[0][3]),
            f64::from(p.m[1][3]),
            f64::from(p.m[2][3]),
        );
        for &(id, at, carries) in parts[si].as_ref().into_iter().flatten() {
            (out.tint, out.bears, out.storey) = (p.tint, p.bears && carries, p.storey);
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

    /// Lists, for each city building, how many pieces are open skins or glued lumps.
    #[test]
    #[ignore = "report: cargo test --release -p foreplay-polyamour solid_audit -- --ignored --nocapture"]
    fn report() {
        for (set, list) in SETS
            .iter()
            .filter(|s| matches!(s.0, "London" | "Paris" | "Berlin"))
        {
            for l in *list {
                let light = (l.build)().expect(l.id);
                let m = apart(&light);
                let bearing = m.pieces.iter().filter(|p| p.bears).count();
                println!(
                    "{set} / {}: light {} pieces, apart {} pieces ({bearing} bearing), {} shapes",
                    l.id,
                    light.pieces.len(),
                    m.pieces.len(),
                    m.shapes.len()
                );
                let faults: Vec<SolidFault> = m
                    .shapes
                    .iter()
                    .map(|s| solid_fault(&s.lods[0].mesh))
                    .collect();
                let mut open = std::collections::BTreeMap::<String, (usize, usize, usize)>::new();
                for p in &m.pieces {
                    let f = faults[p.shape as usize];
                    let e = open
                        .entry(format!("{:?}", m.shapes[p.shape as usize].stuff))
                        .or_default();
                    e.0 += 1;
                    e.1 += usize::from(f.open_edges > 0);
                    e.2 += usize::from(f.lumps > 1);
                }
                for (s, (n, o, g)) in open {
                    {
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
        for l in crate::landmark_set::SETS
            .iter()
            .filter(|s| matches!(s.0, "London" | "Paris" | "Berlin"))
            .flat_map(|s| s.1.iter())
        {
            let m = apart(&(l.build)().unwrap());
            let mut seen = std::collections::BTreeMap::<(String, usize, usize), usize>::new();
            for p in &m.pieces {
                let s = &m.shapes[p.shape as usize];
                let f = solid_fault(&s.lods[0].mesh);
                if f.open_edges > 0 {
                    *seen
                        .entry((
                            format!("{:?}", s.stuff),
                            s.lods[0].mesh.vertices.len(),
                            f.open_edges,
                        ))
                        .or_default() += 1;
                }
            }
            let mut v: Vec<_> = seen.into_iter().collect();
            v.sort_by_key(|e| std::cmp::Reverse(e.1));
            println!("{}: {:?}", l.id, &v[..v.len().min(6)]);
        }
    }
}
