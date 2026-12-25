// SPDX-License-Identifier: MPL-2.0
//! Levels of detail for meshes made of many small, hard-edged pieces: houses, carved stone, props.
//!
//! The simplifier of [`ClusterDagBuilder`](crate::nanite_cluster_gpu::ClusterDagBuilder) keeps every
//! vertex where two normals or two colours meet, so a wall of blocks never gets simpler. Here a
//! place moves as a whole, and each triangle corner *carries* its own normal, uv and look along:
//! it takes a corner of the same look that is already there, or else a new vertex is made, the
//! place of one and the skin of the other. Groups of clusters are simplified at the same time on
//! all processors.

use crate::nanite_cluster_gpu::ClusterVertex;
use bevy_math::{DVec3, Vec3};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Everything the simplifier reads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Skins<'a> {
    pub vertices: &'a [ClusterVertex],
    /// Which look (material, colour) each vertex has; looks never blend into one another.
    pub looks: &'a [u32],
    /// One number for each place.
    pub places: &'a [u32],
    /// How many clusters of the level touch each place.
    pub touching: &'a [u32],
}

/// A corner of a simplified triangle: a vertex there was, or the place of one with the skin of
/// another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Corner {
    Old(u32),
    New { at: u32, skin: u32 },
}

#[derive(Clone, Copy, Default)]
struct Planes {
    m: [f64; 6],
    b: DVec3,
    c: f64,
    w: f64,
}

impl Planes {
    fn of(n: DVec3, d: f64, w: f64) -> Self {
        Self { m: [n.x * n.x, n.x * n.y, n.x * n.z, n.y * n.y, n.y * n.z, n.z * n.z].map(|x| x * w), b: n * (d * w), c: d * d * w, w }
    }
    fn add(&mut self, o: &Self) {
        for (a, b) in self.m.iter_mut().zip(o.m) {
            *a += b;
        }
        self.b += o.b;
        self.c += o.c;
        self.w += o.w;
    }
    /// Mean square distance of a point to the planes.
    fn far(&self, p: DVec3) -> f64 {
        if self.w < 1e-18 {
            return 0.0;
        }
        let m = &self.m;
        let q = m[0] * p.x * p.x + m[3] * p.y * p.y + m[5] * p.z * p.z + 2.0 * (m[1] * p.x * p.y + m[2] * p.x * p.z + m[4] * p.y * p.z) + 2.0 * self.b.dot(p) + self.c;
        (q / self.w).max(0.0)
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Cost(f64);
impl Eq for Cost {}
impl PartialOrd for Cost {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cost {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&o.0)
    }
}

/// Halves a group of triangles. Gives the triangles and how far, in metres, they may be off;
/// `None` when little can go.
pub(crate) fn halve(tris: &[[u32; 3]], group_touching: &HashMap<u32, u32>, s: Skins<'_>) -> Option<(Vec<[Corner; 3]>, f32)> {
    let nt = tris.len();
    let mut local: HashMap<u32, u32> = HashMap::with_capacity(nt);
    // a vertex that stands at each local place
    let mut at: Vec<u32> = Vec::with_capacity(nt);
    // corners: (local place, skin)
    let mut place: Vec<[u32; 3]> = Vec::with_capacity(nt);
    let mut skin: Vec<[Corner; 3]> = tris.iter().map(|t| t.map(Corner::Old)).collect();
    for t in tris {
        place.push(t.map(|g| {
            *local.entry(s.places[g as usize]).or_insert_with(|| {
                at.push(g);
                at.len() as u32 - 1
            })
        }));
    }
    let nv = at.len();
    let origin = DVec3::from(s.vertices[at[0] as usize].pos.map(f64::from));
    let pos: Vec<DVec3> = at.iter().map(|&g| DVec3::from(s.vertices[g as usize].pos.map(f64::from)) - origin).collect();
    let locked: Vec<bool> = at
        .iter()
        .map(|&g| {
            let p = s.places[g as usize];
            group_touching.get(&p).copied().unwrap_or(0) < s.touching[p as usize]
        })
        .collect();

    let mut alive = vec![true; nt];
    let mut live = nt;
    let mut round: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut planes = vec![Planes::default(); nv];
    // how many triangles, the normal and area of the first, and whether the next lies flat against it
    let mut edges: HashMap<(u32, u32), (u32, DVec3, f64, bool)> = HashMap::with_capacity(nt * 2);
    for (k, t) in place.iter().enumerate() {
        if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
            alive[k] = false;
            live -= 1;
            continue;
        }
        let p = t.map(|i| pos[i as usize]);
        let n = (p[1] - p[0]).cross(p[2] - p[0]);
        let area = n.length() * 0.5;
        let n = n.normalize_or_zero();
        let q = Planes::of(n, -n.dot(p[0]), area);
        for i in 0..3 {
            round[t[i] as usize].push(k as u32);
            planes[t[i] as usize].add(&q);
            let (a, b) = (t[i], t[(i + 1) % 3]);
            let e = edges.entry((a.min(b), a.max(b))).or_insert((0, n, area, false));
            e.0 += 1;
            e.3 |= e.1.dot(n) < -0.95;
        }
    }
    // open edges hold their line: a plane stands on them. So do the edges of thin sheets seen from
    // both sides. Those inside the mesh but on the rim of this group are locked anyway
    for (&(a, b), &(count, n, area, flat)) in &edges {
        if count == 1 || flat {
            let side = (pos[b as usize] - pos[a as usize]).cross(n).normalize_or_zero();
            let q = Planes::of(side, -side.dot(pos[a as usize]), area.max(1e-9) * 2.0);
            planes[a as usize].add(&q);
            planes[b as usize].add(&q);
        }
    }
    drop(edges);

    let mut gone = vec![false; nv];
    let mut turn = vec![0u32; nv];
    let mut heap: BinaryHeap<Reverse<(Cost, u32, u32, u32)>> = BinaryHeap::with_capacity(nt * 3);
    // a group shares its worst error, so the smallest goes first
    let cost = |u: u32, v: u32, planes: &[Planes]| {
        let (a, b) = (&planes[u as usize], &planes[v as usize]);
        let p = pos[v as usize];
        let mut both = *a;
        both.add(b);
        a.far(p).max(both.far(p))
    };
    let push = |u: u32, v: u32, planes: &[Planes], turn: &[u32], heap: &mut BinaryHeap<_>| {
        if !locked[u as usize] {
            let c = cost(u, v, planes) + pos[u as usize].distance_squared(pos[v as usize]) * 1e-6;
            heap.push(Reverse((Cost(c), u, v, turn[u as usize].wrapping_add(turn[v as usize]))));
        }
    };
    for (k, t) in place.iter().enumerate() {
        if alive[k] {
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                push(t[a], t[b], &planes, &turn, &mut heap);
                push(t[b], t[a], &planes, &turn, &mut heap);
            }
        }
    }
    let vertex = |c: Corner| match c {
        Corner::Old(g) => (g, g),
        Corner::New { at, skin } => (at, skin),
    };
    // `easy`: the error of the first fifth
    let (mut worst, mut easy) = (0.0f64, 0.0f64);
    let mut near: Vec<u32> = Vec::new();
    while live > nt / 2 {
        let Some(Reverse((_, u, v, when))) = heap.pop() else { break };
        let (ui, vi) = (u as usize, v as usize);
        if gone[ui] || gone[vi] || when != turn[ui].wrapping_add(turn[vi]) {
            continue;
        }
        let error = cost(u, v, &planes).sqrt();
        // what comes now costs far more than the rest did: better a smaller step than a coarse one
        if live * 5 <= nt * 4 && error > (4.0 * easy).max(0.001) {
            break;
        }
        if live * 5 > nt * 4 {
            easy = easy.max(error);
        }
        // a triangle may turn over only when the step is as small as the error
        let tiny = pos[ui].distance(pos[vi]) <= 1.5 * error;
        let mut linked = false;
        let mut bad = false;
        for &k in &round[ui] {
            let t = place[k as usize];
            if !alive[k as usize] {
                continue;
            }
            if t.contains(&v) {
                linked = true;
                continue;
            }
            let old = t.map(|i| pos[i as usize]);
            let new = t.map(|i| pos[if i == u { vi } else { i as usize }]);
            let cross = |p: [DVec3; 3]| (p[1] - p[0]).cross(p[2] - p[0]);
            let (a, b) = (cross(old), cross(new));
            if !tiny && (b.length_squared() < 1e-18 || a.normalize_or_zero().dot(b.normalize_or_zero()) < 0.35) {
                bad = true;
                break;
            }
        }
        if !linked || bad {
            continue;
        }
        worst = worst.max(error);
        // skins at the new place, those of the closing triangles first
        let mut there: Vec<(Option<Corner>, Corner)> = Vec::with_capacity(16);
        for &k in &round[vi] {
            if !alive[k as usize] {
                continue;
            }
            let t = place[k as usize];
            let mine = |i: u32| t.iter().position(|&x| x == i).map(|j| skin[k as usize][j]);
            if let Some(c) = mine(v) {
                there.push((mine(u), c));
            }
        }
        there.sort_by_key(|x| x.0.is_none());
        let step = pos[ui].distance(pos[vi]) as f32;
        let moved = |c: Corner| {
            if let Some(x) = there.iter().find(|x| x.0 == Some(c)) {
                return x.1;
            }
            let (_, from) = vertex(c);
            let a = &s.vertices[from as usize];
            let same = |x: &&(Option<Corner>, Corner)| {
                let (_, to) = vertex(x.1);
                let b = &s.vertices[to as usize];
                let uv = (a.uv[0] - b.uv[0]).hypot(a.uv[1] - b.uv[1]);
                s.looks[from as usize] == s.looks[to as usize] && Vec3::from(a.normal).dot(Vec3::from(b.normal)) > 0.9 && uv < step * 2.0 + 0.02
            };
            if let Some(x) = there.iter().find(same) {
                return x.1;
            }
            Corner::New { at: at[vi], skin: from }
        };
        let mine = std::mem::take(&mut round[ui]);
        for k in mine {
            let k = k as usize;
            if !alive[k] {
                continue;
            }
            if place[k].contains(&v) {
                alive[k] = false;
                live -= 1;
                continue;
            }
            for j in 0..3 {
                if place[k][j] == u {
                    skin[k][j] = moved(skin[k][j]);
                    place[k][j] = v;
                }
            }
            round[vi].push(k as u32);
        }
        // two triangles on the same three places, back to back or twice the same, hide each other
        let mine: Vec<u32> = round[vi].iter().copied().filter(|&k| alive[k as usize]).collect();
        let key = |k: u32| {
            let mut t = place[k as usize];
            t.sort_unstable();
            t
        };
        let mut seen: HashMap<[u32; 3], u32> = HashMap::with_capacity(mine.len());
        for &k in &mine {
            if let Some(&o) = seen.get(&key(k)) {
                alive[k as usize] = false;
                live -= 1;
                // facing away from each other: nothing is left of the pair
                let turned = {
                    let (a, b) = (place[k as usize], place[o as usize]);
                    let j = b.iter().position(|&x| x == a[0]).unwrap_or(0);
                    b[(j + 1) % 3] != a[1]
                };
                if turned && alive[o as usize] {
                    alive[o as usize] = false;
                    live -= 1;
                }
            } else {
                seen.insert(key(k), k);
            }
        }
        round[vi] = mine.into_iter().filter(|&k| alive[k as usize]).collect();
        gone[ui] = true;
        let q = planes[ui];
        planes[vi].add(&q);
        turn[ui] = turn[ui].wrapping_add(1);
        turn[vi] = turn[vi].wrapping_add(1);
        near.clear();
        for &k in &round[vi] {
            for i in place[k as usize] {
                if i != v && !near.contains(&i) {
                    near.push(i);
                }
            }
        }
        for &n in &near {
            push(v, n, &planes, &turn, &mut heap);
            push(n, v, &planes, &turn, &mut heap);
        }
    }
    if live * 8 > nt * 7 {
        return None;
    }
    let out = (0..nt).filter(|&k| alive[k]).map(|k| skin[k]).collect();
    Some((out, worst as f32))
}
