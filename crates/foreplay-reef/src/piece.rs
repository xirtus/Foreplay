// SPDX-License-Identifier: MPL-2.0
//! From a finished grid to what a game draws and swims round.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;

use bevy_math::{DVec3, Vec3};
use foreplay_quarry::grid::{Grid, layers};
use foreplay_quarry::mesh::{Soup, nets};
use foreplay_quarry::{GroundGrid, Lod, Vertex, seat};

/// Non-cryptographic hash for internal edge/cell/vertex maps (replaces SipHash overhead).
#[derive(Default)]
pub(crate) struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0 ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.0 = (self.0 ^ u64::from(i as u32)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

/// A finished piece of reef. Its origin is on the sea floor, near the middle of its foot.
#[derive(Clone, Debug)]
pub struct Piece {
    /// Number for `ReefAt::kind` in the look.
    pub kind: u32,
    /// Finest first. `uv.x` depends on the kind, `uv.y` is the share of the open water above
    /// that the point sees, and `aux` how open its close surroundings are.
    pub lods: Vec<Lod>,
    /// Signed distance along the sea floor to the piece, metres: negative under it.
    pub footprint: GroundGrid,
    /// Height of its top above the sea floor, `NO_ROCK` beside it.
    pub top: GroundGrid,
    /// Signed distance in open water, metres, on a coarse grid: keep swimmers and fish out of the
    /// rock with it, and let them through an arch.
    pub solid: Grid,
    /// Largest distance of a vertex from the origin.
    pub reach: f32,
}

/// Turn air that has no way out into rock, so there are no unseen skins inside.
pub(crate) fn fill_voids(g: &mut Grid) {
    let [nx, ny, nz] = g.n;
    let slice = nx * ny;
    let mut seen = vec![false; g.v.len()];
    let mut stack = Vec::with_capacity(slice.min(4096));
    stack.push((0usize, 0usize, 0usize, 0usize));
    seen[0] = true;
    while let Some((x, y, z, k)) = stack.pop() {
        let mut go = |ok: bool, nx_: usize, ny_: usize, nz_: usize, q: usize| {
            if ok && !seen[q] && g.v[q] >= 0.0 {
                seen[q] = true;
                stack.push((nx_, ny_, nz_, q));
            }
        };
        go(x > 0, x.wrapping_sub(1), y, z, k.wrapping_sub(1));
        go(x + 1 < nx, x + 1, y, z, k + 1);
        go(y > 0, x, y.wrapping_sub(1), z, k.wrapping_sub(nx));
        go(y + 1 < ny, x, y + 1, z, k + nx);
        go(z > 0, x, y, z.wrapping_sub(1), k.wrapping_sub(slice));
        go(z + 1 < nz, x, y, z + 1, k + slice);
    }
    for (v, s) in g.v.iter_mut().zip(seen) {
        if *v >= 0.0 && !s {
            *v = -*v - 1e-6;
        }
    }
}

/// True distances from a grid whose sign is right but whose values are only good near the skin.
#[must_use]
pub fn distances(g: &Grid) -> Grid {
    let [nx, ny, nz] = g.n;
    let slice = nx * ny;
    let far = 1.0e6;
    let mut d: Vec<f32> = g
        .v
        .iter()
        .map(|v| if v.abs() < g.h { v.abs() } else { far })
        .collect();
    // Precompute the 13 forward/backward chamfer neighbor offsets and exact weights.
    let mut near = [([0isize; 3], 0.0f32); 13];
    let mut m = 0usize;
    for k in 0..27 {
        let c = [k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1];
        if c[0] + 3 * c[1] + 9 * c[2] < 0 {
            near[m] = (
                c,
                g.h * ((c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) as f32).sqrt(),
            );
            m += 1;
        }
    }
    let off_fwd: [(isize, f32); 13] =
        near.map(|(o, w)| (o[0] + nx as isize * (o[1] + ny as isize * o[2]), w));
    let off_bwd: [(isize, f32); 13] = off_fwd.map(|(off, w)| (-off, w));

    // Forward pass: border rows checked, interior uses direct stride offsets with 0 divisions.
    let (nxi, nyi, nzi) = (nx as isize, ny as isize, nz as isize);
    for z in 0..nz {
        let z_ok = z > 0 && z + 1 < nz;
        let zb = z * slice;
        for y in 0..ny {
            let y_ok = y > 0 && y + 1 < ny;
            let row = zb + y * nx;
            if z_ok && y_ok && nx >= 3 {
                let i0 = row;
                let mut best0 = d[i0];
                for &(o, w) in &near {
                    let qx = o[0];
                    if qx >= 0 {
                        let q = (qx + nxi * ((y as isize + o[1]) + nyi * (z as isize + o[2]))) as usize;
                        best0 = best0.min(d[q] + w);
                    }
                }
                d[i0] = best0;
                for i in row + 1..row + nx - 1 {
                    let mut best = d[i];
                    for &(off, w) in &off_fwd {
                        let q = (i as isize + off) as usize;
                        best = best.min(d[q] + w);
                    }
                    d[i] = best;
                }
                let ix = row + nx - 1;
                let mut bestx = d[ix];
                for &(o, w) in &near {
                    let qx = nxi - 1 + o[0];
                    if qx < nxi {
                        let q = (qx + nxi * ((y as isize + o[1]) + nyi * (z as isize + o[2]))) as usize;
                        bestx = bestx.min(d[q] + w);
                    }
                }
                d[ix] = bestx;
            } else {
                for x in 0..nx {
                    let i = row + x;
                    let mut best = d[i];
                    for &(o, w) in &near {
                        let (qx, qy, qz) = (x as isize + o[0], y as isize + o[1], z as isize + o[2]);
                        if qx >= 0 && qy >= 0 && qz >= 0 && qx < nxi && qy < nyi && qz < nzi {
                            let q = (qx + nxi * (qy + nyi * qz)) as usize;
                            best = best.min(d[q] + w);
                        }
                    }
                    d[i] = best;
                }
            }
        }
    }

    // Backward pass: exact reverse order matching original chamfer sweep.
    for z in (0..nz).rev() {
        let z_ok = z > 0 && z + 1 < nz;
        let zb = z * slice;
        for y in (0..ny).rev() {
            let y_ok = y > 0 && y + 1 < ny;
            let row = zb + y * nx;
            if z_ok && y_ok && nx >= 3 {
                let ix = row + nx - 1;
                let mut bestx = d[ix];
                for &(o, w) in &near {
                    let qx = nxi - 1 - o[0];
                    if qx < nxi {
                        let q = (qx + nxi * ((y as isize - o[1]) + nyi * (z as isize - o[2]))) as usize;
                        bestx = bestx.min(d[q] + w);
                    }
                }
                d[ix] = bestx;
                for i in (row + 1..row + nx - 1).rev() {
                    let mut best = d[i];
                    for &(off, w) in &off_bwd {
                        let q = (i as isize + off) as usize;
                        best = best.min(d[q] + w);
                    }
                    d[i] = best;
                }
                let i0 = row;
                let mut best0 = d[i0];
                for &(o, w) in &near {
                    let qx = -o[0];
                    if qx >= 0 {
                        let q = (qx + nxi * ((y as isize - o[1]) + nyi * (z as isize - o[2]))) as usize;
                        best0 = best0.min(d[q] + w);
                    }
                }
                d[i0] = best0;
            } else {
                for x in (0..nx).rev() {
                    let i = row + x;
                    let mut best = d[i];
                    for &(o, w) in &near {
                        let (qx, qy, qz) = (x as isize - o[0], y as isize - o[1], z as isize - o[2]);
                        if qx >= 0 && qy >= 0 && qz >= 0 && qx < nxi && qy < nyi && qz < nzi {
                            let q = (qx + nxi * (qy + nyi * qz)) as usize;
                            best = best.min(d[q] + w);
                        }
                    }
                    d[i] = best;
                }
            }
        }
    }
    Grid {
        v: d.iter()
            .zip(&g.v)
            .map(|(d, v)| if *v < 0.0 { -d } else { *d })
            .collect(),
        ..g.clone()
    }
}

fn sky_rays() -> &'static ([(Vec3, f32); 18], f32) {
    static RAYS: OnceLock<([(Vec3, f32); 18], f32)> = OnceLock::new();
    RAYS.get_or_init(|| {
        let mut all = 0.0f32;
        let mut arr = [(Vec3::ZERO, 0.0f32); 18];
        for (i, slot) in arr.iter_mut().enumerate() {
            let t = (i as f32 + 0.5) / 18.0;
            let a = i as f32 * 2.399_963;
            let y = 0.12 + 0.88 * t;
            let r = (1.0 - y * y).sqrt();
            let w = y * y;
            all += w;
            *slot = (Vec3::new(r * libm::cosf(a), y, r * libm::sinf(a)), w);
        }
        (arr, 1.0 / all)
    })
}

/// Share of the light from above that reaches a point on the skin, 0..1.
fn skylight(solid: &Grid, p: Vec3, n: Vec3, from: f32, far: f32) -> f32 {
    let (rays, inv_all) = sky_rays();
    let origin = p + n * from;
    let step_min = solid.h * 0.7;
    let mut got = 0.0f32;
    for &(d, w) in rays {
        if n.dot(d) <= 0.0 {
            continue;
        }
        let mut s = from;
        let mut free = 1.0f32;
        while s < far {
            let e = solid.sample(origin + d * s);
            free = free.min(0.5 + e * 2.5 / (s + from));
            if free <= 0.0 {
                break;
            }
            s += e.abs().max(step_min);
        }
        got += w * free.clamp(0.0, 1.0);
    }
    got * inv_all
}

/// Light and shelter round a piece, for the channels of its vertices.
pub(crate) struct Surroundings<'a> {
    g: &'a Grid,
    rough: &'a Grid,
    near: Vec<f32>,
    mid: Vec<f32>,
    l: f32,
}

impl<'a> Surroundings<'a> {
    /// `rough` holds true distances of the same thing, on cells that may be wider.
    pub(crate) fn new(g: &'a Grid, rough: &'a Grid, l: f32) -> Self {
        Self {
            near: g.solid((l * 0.008).max(g.h * 1.6)),
            mid: g.solid(l * 0.035),
            g,
            rough,
            l,
        }
    }
    pub(crate) fn vertex(&self, p: Vec3, n: Vec3, own: f32) -> Vertex {
        let shut = |f: &[f32]| 1.0 - (self.g.sample_of(f, p) - 0.5).max(0.0) * 2.0;
        Vertex {
            pos: p.to_array(),
            normal: n.to_array(),
            uv: [
                own.clamp(0.0, 1.0),
                skylight(self.rough, p, n, self.rough.h * 1.1, self.l),
            ],
            aux: (shut(&self.near) * shut(&self.mid)).clamp(0.0, 1.0),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    #[inline]
    fn plane(n: DVec3, d: f64, w: f64) -> Self {
        Self(
            [
                n.x * n.x,
                n.x * n.y,
                n.x * n.z,
                n.x * d,
                n.y * n.y,
                n.y * n.z,
                n.y * d,
                n.z * n.z,
                n.z * d,
                d * d,
            ]
            .map(|v| v * w),
        )
    }
    #[inline]
    fn add(&mut self, o: &Self) {
        for (a, b) in self.0.iter_mut().zip(o.0) {
            *a += b;
        }
    }
    #[inline]
    fn sum(a: &Self, b: &Self) -> Self {
        let mut out = *a;
        out.add(b);
        out
    }
    #[inline]
    fn cost(&self, p: DVec3) -> f64 {
        let q = &self.0;
        q[0] * p.x * p.x
            + 2.0 * (q[1] * p.x * p.y + q[2] * p.x * p.z + q[3] * p.x)
            + q[4] * p.y * p.y
            + 2.0 * (q[5] * p.y * p.z + q[6] * p.y)
            + q[7] * p.z * p.z
            + 2.0 * q[8] * p.z
            + q[9]
    }
    #[inline]
    fn best(&self, a: DVec3, b: DVec3) -> DVec3 {
        let q = &self.0;
        let c0 = DVec3::new(q[0], q[1], q[2]);
        let c1 = DVec3::new(q[1], q[4], q[5]);
        let c2 = DVec3::new(q[2], q[5], q[7]);
        let r = -DVec3::new(q[3], q[6], q[8]);
        let c12 = c1.cross(c2);
        let det = c0.dot(c12);
        let mid = (a + b) * 0.5;
        let size = (q[0] + q[4] + q[7]).max(1e-300);
        let p = if det.abs() > 1e-4 * size * size * size {
            DVec3::new(r.dot(c12), c0.dot(r.cross(c2)), c0.dot(c1.cross(r))) / det
        } else {
            mid
        };
        if p.distance_squared(mid) <= a.distance_squared(b) {
            p
        } else {
            mid
        }
    }
}

/// Compact heap entry (recomputes optimal placement only when popping a live edge).
#[derive(Clone, Copy)]
struct HeapEdge {
    cost: f64,
    a: u32,
    b: u32,
    age: u32,
}
impl PartialEq for HeapEdge {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for HeapEdge {}
impl PartialOrd for HeapEdge {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for HeapEdge {
    fn cmp(&self, o: &Self) -> Ordering {
        o.cost
            .total_cmp(&self.cost)
            .then(o.a.cmp(&self.a))
            .then(o.b.cmp(&self.b))
    }
}

/// Flat linked-list vertex->triangle adjacency (0 per-vertex heap allocations).
struct Adj {
    head: Vec<u32>,
    tri: Vec<u32>,
    next: Vec<u32>,
    free: u32,
}

impl Adj {
    fn new(verts: usize, tris: usize) -> Self {
        Self {
            head: vec![u32::MAX; verts],
            tri: Vec::with_capacity(tris * 3),
            next: Vec::with_capacity(tris * 3),
            free: u32::MAX,
        }
    }
    #[inline]
    fn is_empty(&self, v: usize) -> bool {
        self.head[v] == u32::MAX
    }
    #[inline]
    fn push(&mut self, v: usize, t: u32) {
        let h = self.head[v];
        if self.free != u32::MAX {
            let slot = self.free;
            self.free = self.next[slot as usize];
            self.tri[slot as usize] = t;
            self.next[slot as usize] = h;
            self.head[v] = slot;
        } else {
            let slot = self.tri.len() as u32;
            self.tri.push(t);
            self.next.push(h);
            self.head[v] = slot;
        }
    }
    #[inline]
    fn remove(&mut self, v: usize, t: u32) {
        let mut prev = u32::MAX;
        let mut cur = self.head[v];
        while cur != u32::MAX {
            let n = self.next[cur as usize];
            if self.tri[cur as usize] == t {
                if prev == u32::MAX {
                    self.head[v] = n;
                } else {
                    self.next[prev as usize] = n;
                }
                self.next[cur as usize] = self.free;
                self.free = cur;
                return;
            }
            prev = cur;
            cur = n;
        }
    }
}

/// Fast QEM edge collapse preserving the closed/flip/`far`/`held` invariants of
/// `foreplay_quarry::mesh::coarser_held` with zero per-vertex `Vec` allocations,
/// compact heap entries, `O(deg)` stamped common-neighbor counting, and sqrt-free flip checks.
fn fast_coarser_held(m: &Soup, targets: &[usize], far: f32, held: &[bool]) -> Vec<Soup> {
    let fixed = |v: u32| held.get(v as usize).copied().unwrap_or(false);
    let mut p: Vec<DVec3> = m.p.iter().map(|v| v.as_dvec3()).collect();
    let mut tri: Vec<[u32; 3]> = m.i.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
    let mut live = vec![true; tri.len()];
    let mut adj = Adj::new(p.len(), tri.len());
    let mut q = vec![Quadric::default(); p.len()];
    for (k, t) in tri.iter().enumerate() {
        let [a, b, c] = t.map(|i| p[i as usize]);
        let n = (b - a).cross(c - a);
        let area = n.length();
        let n = n.normalize_or_zero();
        let f = Quadric::plane(n, -n.dot(a), area);
        for &i in t {
            q[i as usize].add(&f);
            adj.push(i as usize, k as u32);
        }
    }
    let mut age = vec![0u32; p.len()];
    let make_edge = |a: u32, b: u32, p: &[DVec3], q: &[Quadric], age: &[u32]| {
        let (a, b) = (a.min(b), a.max(b));
        let s = Quadric::sum(&q[a as usize], &q[b as usize]);
        let x = s.best(p[a as usize], p[b as usize]);
        let l = p[a as usize].distance_squared(p[b as usize]);
        HeapEdge {
            cost: s.cost(x).max(0.0) + 1e-9 * l * l,
            a,
            b,
            age: age[a as usize].wrapping_add(age[b as usize]),
        }
    };
    let mut heap = BinaryHeap::with_capacity(tri.len() * 2);
    for t in &tri {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if a < b && !fixed(a) && !fixed(b) {
                heap.push(make_edge(a, b, &p, &q, &age));
            }
        }
    }
    let far2 = f64::from(far * far);
    let mut stamp = 0u32;
    let mut mark = vec![0u32; p.len()];
    let mut nbrs = Vec::with_capacity(32);
    let mut moved = Vec::with_capacity(32);
    let mut count = tri.len();
    let mut out = Vec::with_capacity(targets.len());
    for &target in targets {
        let mut last = count;
        while count > target {
            let Some(e) = heap.pop() else {
                if last == count {
                    break;
                }
                last = count;
                for (t, &ok) in tri.iter().zip(&live) {
                    if !ok {
                        continue;
                    }
                    for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                        if a < b && !fixed(a) && !fixed(b) {
                            heap.push(make_edge(a, b, &p, &q, &age));
                        }
                    }
                }
                continue;
            };
            let (a, b) = (e.a as usize, e.b as usize);
            if fixed(e.a)
                || fixed(e.b)
                || adj.is_empty(a)
                || adj.is_empty(b)
                || e.age != age[a].wrapping_add(age[b])
            {
                continue;
            }
            let skin = q[a].0[0] + q[a].0[4] + q[a].0[7] + q[b].0[0] + q[b].0[4] + q[b].0[7];
            if e.cost > far2 * skin {
                continue;
            }
            // Stamp-based link condition check: count distinct common neighbors in O(deg) with zero sort.
            stamp = stamp.wrapping_add(2);
            if stamp == 0 {
                mark.fill(0);
                stamp = 2;
            }
            let mut cur = adj.head[a];
            while cur != u32::MAX {
                for &v in &tri[adj.tri[cur as usize] as usize] {
                    if v != e.a {
                        mark[v as usize] = stamp;
                    }
                }
                cur = adj.next[cur as usize];
            }
            let mut common = 0usize;
            let mut cur = adj.head[b];
            while cur != u32::MAX {
                for &v in &tri[adj.tri[cur as usize] as usize] {
                    if v != e.b && mark[v as usize] == stamp {
                        mark[v as usize] = stamp + 1;
                        common += 1;
                    }
                }
                cur = adj.next[cur as usize];
            }
            if common != 2 {
                continue;
            }
            let s = Quadric::sum(&q[a], &q[b]);
            let best_p = s.best(p[a], p[b]);
            let turns = |v: usize, o: u32, to: DVec3| {
                let vu = v as u32;
                let mut c = adj.head[v];
                while c != u32::MAX {
                    let t = tri[adj.tri[c as usize] as usize];
                    c = adj.next[c as usize];
                    if t[0] == o || t[1] == o || t[2] == o {
                        continue;
                    }
                    let old = t.map(|i| p[i as usize]);
                    let new = t.map(|i| if i == vu { to } else { p[i as usize] });
                    let x = (old[1] - old[0]).cross(old[2] - old[0]);
                    let y = (new[1] - new[0]).cross(new[2] - new[0]);
                    let d = x.dot(y);
                    // Equivalent to d <= 0.1 * |x| * |y| with zero square roots.
                    if d <= 0.0 || d * d <= 0.01 * x.length_squared() * y.length_squared() {
                        return true;
                    }
                }
                false
            };
            let places = [best_p, (p[a] + p[b]) * 0.5, p[a], p[b]];
            let Some(to) = places
                .into_iter()
                .find(|&to| !turns(a, e.b, to) && !turns(b, e.a, to))
            else {
                continue;
            };
            moved.clear();
            let mut cur = adj.head[b];
            while cur != u32::MAX {
                let next = adj.next[cur as usize];
                moved.push(adj.tri[cur as usize]);
                adj.next[cur as usize] = adj.free;
                adj.free = cur;
                cur = next;
            }
            adj.head[b] = u32::MAX;
            for &t in &moved {
                let c = &mut tri[t as usize];
                if c[0] == e.a || c[1] == e.a || c[2] == e.a {
                    live[t as usize] = false;
                    count -= 1;
                    for &i in c.iter() {
                        if i != e.b {
                            adj.remove(i as usize, t);
                        }
                    }
                } else {
                    for i in c.iter_mut() {
                        if *i == e.b {
                            *i = e.a;
                        }
                    }
                    adj.push(a, t);
                }
            }
            p[a] = to;
            q[a] = s;
            age[a] = age[a].wrapping_add(1);
            age[b] = age[b].wrapping_add(1);
            stamp = stamp.wrapping_add(2);
            if stamp == 0 {
                mark.fill(0);
                stamp = 2;
            }
            nbrs.clear();
            let mut cur = adj.head[a];
            while cur != u32::MAX {
                for &v in &tri[adj.tri[cur as usize] as usize] {
                    if v != e.a && !fixed(v) && mark[v as usize] != stamp {
                        mark[v as usize] = stamp;
                        nbrs.push(v);
                    }
                }
                cur = adj.next[cur as usize];
            }
            for &n in &nbrs {
                heap.push(make_edge(e.a, n, &p, &q, &age));
            }
        }
        if count > target + target / 4 {
            break;
        }
        let mut map = vec![u32::MAX; p.len()];
        let mut s = Soup::default();
        for (t, &ok) in tri.iter().zip(&live) {
            if !ok {
                continue;
            }
            for &i in t {
                let k = &mut map[i as usize];
                if *k == u32::MAX {
                    *k = s.p.len() as u32;
                    s.p.push(p[i as usize].as_vec3());
                }
                s.i.push(*k);
            }
        }
        out.push(s);
    }
    out
}

/// One parallel slab thinning pass: cuts `m` into `slabs` slices along `axis`, decimates each
/// slab with seam vertices held, and welds the surviving seams back into a closed mesh.
fn thin_pass(m: &Soup, axis: usize, slabs: usize, goal_total: usize, far: f32) -> Soup {
    let count = m.i.len() / 3;
    let mid = |t: &[u32]| t.iter().map(|i| m.p[*i as usize][axis]).sum::<f32>();
    let mut order: Vec<f32> = m.i.chunks_exact(3).map(mid).collect();
    order.sort_unstable_by(f32::total_cmp);
    let cuts: Vec<f32> = (1..slabs).map(|k| order[k * count / slabs]).collect();
    let slab = |t: &[u32]| cuts.iter().filter(|c| mid(t) >= **c).count();
    let mut owners = vec![0u16; m.p.len()];
    for t in m.i.chunks_exact(3) {
        let bit = 1u16 << slab(t);
        for i in t {
            owners[*i as usize] |= bit;
        }
    }
    let parts: Vec<Soup> = std::thread::scope(|scope| {
        let work: Vec<_> = (0..slabs)
            .map(|k| {
                let (owners, slab) = (&owners, &slab);
                scope.spawn(move || {
                    let mut to = vec![u32::MAX; m.p.len()];
                    let mut s = Soup::default();
                    let mut held = Vec::new();
                    for t in m.i.chunks_exact(3).filter(|t| slab(t) == k) {
                        for i in t {
                            let i = *i as usize;
                            if to[i] == u32::MAX {
                                to[i] = s.p.len() as u32;
                                s.p.push(m.p[i]);
                                held.push(owners[i].count_ones() > 1);
                            }
                            s.i.push(to[i]);
                        }
                    }
                    let goal = goal_total / slabs + held.iter().filter(|h| **h).count();
                    fast_coarser_held(&s, &[goal], far, &held).pop().unwrap_or(s)
                })
            })
            .collect();
        work.into_iter()
            .map(|w| w.join().expect("thinning"))
            .collect()
    });
    let mut seen: FastMap<[u32; 3], u32> =
        FastMap::with_capacity_and_hasher(m.p.len(), Default::default());
    let mut whole = Soup::default();
    whole.p.reserve(goal_total);
    whole.i.reserve(goal_total * 3);
    for s in parts {
        for i in s.i {
            let p = s.p[i as usize];
            let k = *seen
                .entry(p.to_array().map(f32::to_bits))
                .or_insert_with(|| {
                    whole.p.push(p);
                    whole.p.len() as u32 - 1
                });
            whole.i.push(k);
        }
    }
    whole
}

/// [`fast_coarser_held`] for a large skin: two staggered 8-slab parallel passes unlock every
/// pass-1 seam across all threads before a tiny residual touch-up.
fn thin_out(m: &Soup, target: usize, far: f32) -> Vec<Soup> {
    const SLABS: usize = 8;
    let count = m.i.len() / 3;
    if count < 3 * target {
        return fast_coarser_held(m, &[target], far, &[]);
    }
    let (lo, hi) =
        m.p.iter()
            .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| {
                (a.min(*p), b.max(*p))
            });
    let axis0 = if hi.x - lo.x > hi.z - lo.z { 0 } else { 2 };
    let axis1 = 2 - axis0;
    let mid = thin_pass(m, axis0, SLABS, target * 11 / 10, far);
    let mid2 = if mid.i.len() / 3 > target * 21 / 20 {
        thin_pass(&mid, axis1, SLABS, target, far)
    } else {
        mid
    };
    if mid2.i.len() / 3 <= target {
        vec![mid2]
    } else {
        fast_coarser_held(&mid2, &[target], far, &[])
    }
}

/// Mesh the grid at each number of triangles, finest first, and work out the light.
/// `own` gives `uv.x` at a point of the skin. `thin` keeps slender branches at every level.
pub(crate) fn finish(
    g: &Grid,
    kind: u32,
    targets: &[usize],
    thin: bool,
    own: &(dyn Fn(Vec3) -> f32 + Sync),
) -> Piece {
    let (lo, hi) = g.bounds();
    let l = (hi - lo).max_element();
    let fine = nets(g);
    let mut wide = g.third();
    wide.close();
    let rough = distances(&wide);
    let mut soups = if fine.i.len() / 3 <= targets[0] {
        Vec::new()
    } else {
        thin_out(&fine, targets[0], l * 0.01)
    };
    if soups.is_empty() {
        soups.push(fine);
    }
    let mut targets = targets;
    if thin {
        // Branches would melt away on wider cells, and they have no tunnels: thin the skin itself.
        let more = fast_coarser_held(&soups[0], &targets[1..], l * 0.05, &[]);
        soups.extend(more);
        targets = &targets[soups.len() - 1..];
    }
    // From further off nobody sees the holes, and their tunnels would only be in the way:
    // each next level is cut from a blurred, wider grid and swollen back to the same volume.
    let full = soups[0].volume();
    for (i, target) in targets[1..].iter().enumerate() {
        if i > 0 {
            wide = wide.third();
        }
        let s = wide.solid(wide.h * 1.3);
        let mut soft = Grid {
            v: s.iter().map(|s| (0.5 - s) * 3.0 * wide.h).collect(),
            ..wide.clone()
        };
        fill_voids(&mut soft);
        soft.close();
        let thin = nets(&soft);
        let swell = (full - thin.volume()) / thin.area().max(1e-6);
        for d in &mut soft.v {
            *d -= swell.clamp(-wide.h, wide.h);
        }
        soft.close();
        let m = nets(&soft);
        if m.i.len() / 3 <= *target {
            soups.push(m);
        } else {
            soups.extend(fast_coarser_held(&m, &[*target], l * 0.08, &[]));
        }
    }

    let air = Surroundings::new(g, &rough, l);
    let dress = |s: &Soup| {
        let n = s.normals();
        let mut vertices = vec![Vertex::default(); s.p.len()];
        layers(&mut vertices, 1, |i, v| {
            v[0] = air.vertex(s.p[i], n[i], own(s.p[i]));
        });
        Lod {
            vertices,
            indices: s.i.clone(),
        }
    };
    let (footprint, top) = seat(g, l);
    Piece {
        kind,
        reach: soups[0].p.iter().fold(0.0, |m, p| m.max(p.length())),
        lods: soups.iter().map(dress).collect(),
        footprint,
        top,
        solid: rough,
    }
}
