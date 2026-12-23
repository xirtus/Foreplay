// SPDX-License-Identifier: MPL-2.0
//! Turns a crash laboratory's vehicle into parts for the [`Rig`](crate::rig::Rig), so that our
//! crashes can be held against real tests. No such vehicle ships with this crate.

use crate::rig::{Fix, Item, Role};
use crate::shape::Mesh;
use crate::vehicle::{Join, MatterKind, Vehicle};
use bevy_math::{IVec3, Vec3};
use std::collections::{BTreeMap, HashMap};

const CELL: f32 = 0.02;

fn key(p: Vec3) -> IVec3 {
    (p / CELL).floor().as_ivec3()
}

fn root(up: &mut [u32], mut i: u32) -> u32 {
    while up[i as usize] != i {
        up[i as usize] = up[up[i as usize] as usize];
        i = up[i as usize];
    }
    i
}

/// Volume of a brick that may be folded down to a wedge or a tetrahedron.
fn volume(p: [Vec3; 8]) -> f32 {
    let t = |a: usize, b: usize, c: usize, d: usize| (p[b] - p[a]).cross(p[c] - p[a]).dot(p[d] - p[a]) / 6.0;
    (t(0, 1, 2, 6) + t(0, 2, 3, 6) + t(0, 3, 7, 6) + t(0, 7, 4, 6) + t(0, 4, 5, 6) + t(0, 5, 1, 6)).abs()
}

/// Parts and joints of `v`, turned to the engine's axes: left +x, up +y, forward +z.
#[must_use]
pub fn ready(v: &Vehicle) -> (Vec<Item>, Vec<Fix>) {
    let count = v.parts.len();
    let turn = |p: Vec3| Vec3::new(p.y, p.z, p.x);
    let nodes: Vec<Vec3> = v.nodes.iter().map(|p| turn(*p)).collect();
    let kind = |p: u32| v.matter(p).kind;
    let mut tris: Vec<Vec<[u32; 3]>> = vec![vec![]; count];
    let mut mass = vec![0.0f32; count];
    let mut solid = vec![false; count];
    let mut of = vec![u32::MAX; nodes.len()];
    // where parts share nodes they are one piece of metal
    let mut spots: BTreeMap<(u32, u32), Vec<(Vec3, f32)>> = BTreeMap::new();
    let mut meet = |a: u32, b: u32, at: Vec3, kn: f32| {
        if a != b && a != u32::MAX && b != u32::MAX {
            spots.entry((a.min(b), a.max(b))).or_default().push((at, kn * 1e3));
        }
    };
    let skip = |p: u32| matches!(kind(p), MatterKind::Null | MatterKind::Weld | MatterKind::Link);
    let mut own = |of: &mut Vec<u32>, i: u32, p: u32| {
        let was = of[i as usize];
        if was == u32::MAX {
            of[i as usize] = p;
        } else {
            meet(was, p, nodes[i as usize], 20.0);
        }
    };
    for (s, &p) in v.shells.iter().zip(&v.shell_part) {
        if skip(p) {
            continue;
        }
        let list = &mut tris[p as usize];
        let from = list.len();
        list.push([s[0], s[1], s[2]]);
        if s[3] != s[2] {
            list.push([s[0], s[2], s[3]]);
        }
        let area: f32 = list[from..].iter().map(|t| {
            let c = t.map(|i| nodes[i as usize]);
            (c[1] - c[0]).cross(c[2] - c[0]).length() * 0.5
        }).sum();
        mass[p as usize] += area * v.parts[p as usize].thickness * v.matter(p).density;
        for &i in s {
            own(&mut of, i, p);
        }
    }
    let mut faces: HashMap<[u32; 4], (u32, [u32; 4])> = HashMap::new();
    for (s, &p) in v.solids.iter().zip(&v.solid_part) {
        if skip(p) {
            continue;
        }
        solid[p as usize] = true;
        mass[p as usize] += volume(s.map(|i| nodes[i as usize])) * v.matter(p).density;
        for &i in s {
            own(&mut of, i, p);
        }
        let mut four: Vec<u32> = vec![];
        for &i in s {
            if !four.contains(&i) {
                four.push(i);
            }
        }
        let list = if let [a, b, c, d] = four[..] {
            vec![[a, c, b, b], [a, b, d, d], [b, c, d, d], [c, a, d, d]]
        } else {
            [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]].map(|f| f.map(|i: usize| s[i])).to_vec()
        };
        for q in list {
            let mut k = q;
            k.sort_unstable();
            // wedges and tetrahedra repeat corners, each in its own way
            for j in 1..4 {
                if q.iter().filter(|i| **i == k[j]).count() > 1 && k[j] == k[j - 1] {
                    k[j - 1] = u32::MAX;
                }
            }
            k.sort_unstable();
            if k[2] == u32::MAX {
                continue;
            }
            // a face seen from both sides is inside
            if faces.remove(&k).is_none() {
                faces.insert(k, (p, q));
            }
        }
    }
    let mut outside: Vec<_> = faces.into_values().collect();
    outside.sort_unstable();
    for (p, q) in outside {
        for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
            if t[0] != t[1] && t[1] != t[2] && t[2] != t[0] {
                tris[p as usize].push(t);
            }
        }
    }
    // a honeycomb, such as a radiator core, is a block for our purposes
    let block: Vec<bool> = tris.iter().map(|l| {
        let mut e: HashMap<(u32, u32), u32> = HashMap::new();
        for t in l {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *e.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        e.values().filter(|n| **n > 2).count() * 10 > e.len()
    }).collect();
    let small = |p: u32| ["fanblades", "fanhousing", "hook"].iter().any(|n| v.parts[p as usize].name.contains(n));
    let stiff = |p: u32| block[p as usize] || small(p) || solid[p as usize] || matches!(kind(p), MatterKind::Rigid | MatterKind::Rubber | MatterKind::Elastic);
    // rigid parts that are one body
    let mut up: Vec<u32> = (0..count as u32).collect();
    let mut link: Vec<(u32, Vec3)> = vec![];
    for j in &v.joins {
        match j {
            Join::Same(a, b) => {
                let (a, b) = (root(&mut up, *a), root(&mut up, *b));
                up[a.max(b) as usize] = a.min(b);
            }
            Join::Rides(p, l) => {
                for &i in l {
                    if of[i as usize] == u32::MAX {
                        of[i as usize] = *p;
                    } else {
                        link.push((*p, nodes[i as usize]));
                        meet(*p, of[i as usize], nodes[i as usize], 40.0);
                    }
                }
            }
            _ => {}
        }
    }
    for j in &v.joins {
        match j {
            Join::Weld(l) => {
                for w in l.windows(2) {
                    let (a, b) = (w[0] as usize, w[1] as usize);
                    meet(of[a], of[b], (nodes[a] + nodes[b]) * 0.5, 12.0);
                }
            }
            Join::Joint(l) => {
                for w in l.chunks_exact(2) {
                    let (a, b) = (w[0] as usize, w[1] as usize);
                    meet(of[a], of[b], (nodes[a] + nodes[b]) * 0.5, 60.0);
                }
            }
            _ => {}
        }
    }
    for b in &v.beams {
        let (a, b) = (b[0] as usize, b[1] as usize);
        if nodes[a].distance(nodes[b]) < 0.08 {
            meet(of[a], of[b], (nodes[a] + nodes[b]) * 0.5, 12.0);
        }
    }
    // spot welds drawn as little bricks between two sheets
    let mut grid: HashMap<IVec3, Vec<u32>> = HashMap::new();
    for (i, p) in of.iter().enumerate() {
        if *p != u32::MAX && !solid[*p as usize] {
            grid.entry(key(nodes[i])).or_default().push(i as u32);
        }
    }
    for (s, &p) in v.solids.iter().zip(&v.solid_part) {
        if kind(p) != MatterKind::Weld {
            continue;
        }
        let mid = s.iter().map(|i| nodes[*i as usize]).sum::<Vec3>() / 8.0;
        let mut near: Vec<(f32, u32)> = vec![];
        let k = key(mid);
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    for &i in grid.get(&(k + IVec3::new(x, y, z))).into_iter().flatten() {
                        let (d, q) = (nodes[i as usize].distance_squared(mid), of[i as usize]);
                        match near.iter_mut().find(|n| n.1 == q) {
                            Some(n) => n.0 = n.0.min(d),
                            None => near.push((d, q)),
                        }
                    }
                }
            }
        }
        near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        if let [a, b, ..] = near[..] {
            meet(a.1, b.1, mid, 12.0);
        }
    }
    let there = |p: u32| tris[p as usize].len() >= 2;
    let name = |p: u32| format!("{p} {}", v.parts[p as usize].name);
    let mut fixes = vec![];
    for ((a, b), l) in spots {
        if !there(a) || !there(b) || (stiff(a) && stiff(b) && root(&mut up, a) == root(&mut up, b)) {
            continue;
        }
        let mut kept: Vec<Vec3> = vec![];
        for (at, strength) in l {
            if kept.iter().all(|k| k.distance_squared(at) > 0.03 * 0.03) {
                kept.push(at);
                // the lump is the seat, the sheet brings the node
                let (a, b) = if stiff(a) { (b, a) } else { (a, b) };
                fixes.push(Fix::Pin { a: name(a), b: name(b), at, strength, bridge: f32::INFINITY });
            }
        }
    }
    let mut items = vec![];
    for p in 0..count as u32 {
        if !there(p) {
            continue;
        }
        let mut to: HashMap<u32, u32> = HashMap::new();
        let mut points = vec![];
        let t = tris[p as usize].iter().map(|t| t.map(|i| *to.entry(i).or_insert_with(|| {
            points.push(nodes[i as usize]);
            points.len() as u32 - 1
        }))).collect();
        let role = if stiff(p) { Role::Lump(format!("{}", root(&mut up, p)), true) } else { Role::Sheet(v.matter(p).clone()) };
        items.push(Item { name: name(p), mesh: Mesh { points, tris: t }, sheet: v.parts[p as usize].thickness, mass: mass[p as usize], role, cage: None });
    }
    (items, fixes)
}
