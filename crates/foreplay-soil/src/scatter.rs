// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Turns a [`Soil`] field into things lying on the ground: a rough bare-soil mesh and the many
//! pieces on it (moss tufts, leaves, clods, stones, twigs, roots), each placed as if it had
//! fallen there. Pieces land on whatever lies there already and raise it for the next one, so
//! leaves overlap, clods pile up and big clods roll to the foot of a heap.
//!
//! Nothing here knows about a graphics card. A renderer draws [`Shapes::all`] with [`Piece`]s.
use crate::shapes::{Mesh, Shapes, Vertex};
use crate::Soil;
use foreplay_lattice::util::{Rng, V3, clamp, fbm2, fbm3, lerp, smooth, v3, vn2, vn3};
use std::f32::consts::{PI, TAU};
use std::ops::Range;

/// One placed shape, ready for an instance buffer (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "render", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Piece {
    /// Rows of the 3x4 matrix from shape to world; the place is in the last column.
    pub m: [[f32; 4]; 3],
    /// Index into [`Shapes::all`].
    pub proto: u32,
    /// Colour and detail differ by it.
    pub seed: u32,
    /// What the material needs: a clod's layer (2 humus .. 4 subsoil), a leaf's decay (0 fresh ..
    /// 1 rotten), a moss tuft's age (0 fresh green .. 1 old and brown).
    pub a: f32,
    /// Pore wetness, 0..1.
    pub sat: f32,
}

impl Piece {
    pub fn at(&self) -> [f32; 3] {
        [self.m[0][3], self.m[1][3], self.m[2][3]]
    }
}

/// The square of the field to dress, in world metres.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub x: f32,
    pub z: f32,
    pub half: f32,
}

/// The dressed floor.
#[derive(Clone, Debug)]
pub struct Floor {
    /// Bare soil. `uv` holds the layer (2 humus .. 4 subsoil) and the pore wetness, `aux` how
    /// deep in a crease the point sits.
    pub ground: Mesh,
    pub pieces: Vec<Piece>,
}

const TOP_CELL: f32 = 0.002;

struct Builder<'a> {
    s: &'a Soil,
    sh: &'a Shapes,
    w: Window,
    /// Height of the bare soil per field column.
    base: Vec<f32>,
    moss: Vec<f32>,
    litter: Vec<f32>,
    heap: Vec<f32>,
    has_heap: bool,
    /// Top of everything placed so far.
    top: Vec<f32>,
    /// Where that top is a field stone's.
    rock: Vec<bool>,
    tn: usize,
    low: Vec<f32>,
    r: Rng,
    /// Every piece draws its luck from its own place in its own pass, so digging in one spot
    /// leaves the rest of the floor lying as it was.
    seed: u32,
    pass: u32,
    item: u32,
    out: Vec<Piece>,
}

/// Dress `soil` inside `w`.
pub fn scatter(soil: &Soil, shapes: &Shapes, w: Window, seed: u32) -> Floor {
    let n2 = soil.n * soil.n;
    let (mut base, mut moss, mut litter, mut heap) = (
        Vec::with_capacity(n2),
        Vec::with_capacity(n2),
        Vec::with_capacity(n2),
        Vec::with_capacity(n2),
    );
    let mut has_heap = false;
    for k in 0..n2 {
        let td = soil.turned_depth(k);
        let buried = td > 0.004;
        if td > 0.0 {
            has_heap = true;
        }
        let t = soil.t[k];
        let ip = soil.in_place_top(k);
        base.push(if buried {
            ip + td
        } else {
            ip - t[0] - 0.75 * t[1]
        });
        moss.push(if buried { 0.0 } else { t[0] });
        litter.push(if buried { 0.0 } else { t[1] });
        heap.push(td);
    }
    let tn = (2.0 * w.half / TOP_CELL) as usize;
    let mut b = Builder {
        s: soil,
        sh: shapes,
        w,
        base,
        moss,
        litter,
        heap,
        has_heap,
        top: vec![0.0; tn * tn],
        rock: vec![false; tn * tn],
        tn,
        low: shapes
            .all
            .iter()
            .map(|p| p.lods[0].v.iter().fold(0.0f32, |m, v| m.min(v.pos[1])))
            .collect(),
        r: Rng(1),
        seed,
        pass: 0,
        item: 0,
        out: Vec::new(),
    };
    for j in 0..tn {
        for i in 0..tn {
            let (x, z) = b.top_centre(i, j);
            b.top[j * tn + i] = b.ground(x, z);
        }
    }
    let ground = b.ground_mesh();
    let passes: [fn(&mut Builder<'_>); 10] = [
        |b| b.stones(),
        |b| b.crumbs(),
        |b| b.walls(),
        |b| b.heap(),
        |b| b.moss(),
        |b| b.twigs(0.45),
        |b| b.leaves(),
        |b| b.twigs(0.55),
        |b| b.scraps(),
        |b| b.sorrel(),
    ];
    for (k, pass) in passes.iter().enumerate() {
        b.pass = k as u32 + 1;
        b.item = 0;
        b.luck(0);
        pass(&mut b);
    }
    Floor {
        ground,
        pieces: b.out,
    }
}

impl Builder<'_> {
    fn top_centre(&self, i: usize, j: usize) -> (f32, f32) {
        (
            self.w.x - self.w.half + (i as f32 + 0.5) * TOP_CELL,
            self.w.z - self.w.half + (j as f32 + 0.5) * TOP_CELL,
        )
    }
    fn inside(&self, x: f32, z: f32) -> bool {
        (x - self.w.x).abs() < self.w.half && (z - self.w.z).abs() < self.w.half
    }
    /// A per-column value, smoothed by a cubic B-spline so columns do not show.
    #[inline]
    fn spline(&self, f: &[f32], x: f32, z: f32) -> f32 {
        let n = self.s.n as i32;
        let fx = (x - self.s.origin.0) / self.s.cell - 0.5;
        let fz = (z - self.s.origin.1) / self.s.cell - 0.5;
        let (i, j) = (fx.floor(), fz.floor());
        let wt = |t: f32| {
            let u = 1.0 - t;
            let t2 = t * t;
            let u2 = u * u;
            [
                u2 * u / 6.0,
                (3.0 * t2 * t - 6.0 * t2 + 4.0) / 6.0,
                (3.0 * u2 * u - 6.0 * u2 + 4.0) / 6.0,
                t2 * t / 6.0,
            ]
        };
        let (wx, wz) = (wt(fx - i), wt(fz - j));
        let (i0, j0) = (i as i32, j as i32);
        let ii = [
            (i0 - 1).clamp(0, n - 1) as usize,
            i0.clamp(0, n - 1) as usize,
            (i0 + 1).clamp(0, n - 1) as usize,
            (i0 + 2).clamp(0, n - 1) as usize,
        ];
        let mut s = 0.0;
        for (b, &wb) in wz.iter().enumerate() {
            let row = ((j0 + b as i32 - 1).clamp(0, n - 1) as usize) * self.s.n;
            s += wb
                * (wx[0] * f[row + ii[0]]
                    + wx[1] * f[row + ii[1]]
                    + wx[2] * f[row + ii[2]]
                    + wx[3] * f[row + ii[3]]);
        }
        s
    }
    /// Bare soil height, with the lumps a field column is too coarse for.
    fn ground(&self, x: f32, z: f32) -> f32 {
        let h = self.spline(&self.base, x, z);
        let mut y = h + 0.0035 * fbm2(x * 38.0, z * 38.0, 3) + 0.004 * vn2(x * 14.0, z * 14.0);
        if self.has_heap {
            let hp = smooth(0.005, 0.05, self.spline(&self.heap, x, z));
            if hp > 0.0 {
                // spadefuls: a heap is lumpy at a hand's scale, never a smooth dome
                y += hp * (0.040 * fbm2(x * 6.5 + 3.0, z * 6.5, 3) - 0.010);
            }
        }
        y
    }
    fn slope(&self, x: f32, z: f32) -> (f32, f32) {
        let e = 0.004;
        (
            (self.ground(x + e, z) - self.ground(x - e, z)) / (2.0 * e),
            (self.ground(x, z + e) - self.ground(x, z - e)) / (2.0 * e),
        )
    }
    fn column(&self, x: f32, z: f32) -> usize {
        self.s.at(x, z).map_or(0, |(i, j)| self.s.idx(i, j))
    }
    /// Which layer is at a point of the undisturbed soil, 2 humus .. 4 subsoil. Layers run into
    /// each other in tongues, not along a ruled line.
    fn layer(&self, q: V3) -> f32 {
        let k = self.column(q.x, q.z);
        let b = self.s.bands[k];
        let y = q.y
            + 0.022 * fbm3(v3(q.x * 5.0, q.y * 3.0, q.z * 5.0), 3)
            + 0.016 * vn3(v3(q.x * 19.0, q.y * 9.0, q.z * 19.0))
            + 0.008 * vn3(q * 55.0);
        2.0 + smooth(b[2] + 0.010, b[2] - 0.022, y) + smooth(b[3] + 0.030, b[3] - 0.045, y)
    }
    /// A layer drawn from what a heap holds here.
    fn heap_layer(&mut self, x: f32, z: f32) -> f32 {
        let k = self.column(x, z);
        let kg = self.s.turned[k].kg;
        let v = [
            kg[0] / crate::ALL[0].stuff().rho,
            kg[1] / crate::ALL[1].stuff().rho,
            kg[2] / crate::ALL[2].stuff().rho,
            kg[3] / crate::ALL[3].stuff().rho,
            kg[4] / crate::ALL[4].stuff().rho,
        ];
        let sum: f32 = v[2] + v[3] + v[4];
        if sum <= 0.0 {
            return 3.0;
        }
        // neighbouring clods came off the same spade
        let u = clamp(
            0.5 + 0.75 * fbm2(x * 7.0 + 31.0, z * 7.0, 2) + 0.33 * self.r.s(),
            0.0,
            1.0,
        ) * sum;
        let blur = 0.25 * self.r.s();
        if u < v[2] {
            2.0 + blur.abs()
        } else if u < v[2] + v[3] {
            3.0 + blur
        } else {
            4.0 - blur.abs()
        }
    }
    fn sat(&self, x: f32, z: f32) -> f32 {
        let w = &self.s.wet[self.column(x, z)];
        clamp(w.sat + w.local, 0.0, 1.0)
    }

    /// Start the luck of item `i` of this pass.
    fn luck(&mut self, i: u32) {
        let mut h = self.seed ^ self.pass.wrapping_mul(0x9e37_79b9) ^ i.wrapping_mul(0x85eb_ca6b);
        for m in [0xc2b2_ae35u32, 0x27d4_eb2f] {
            h = (h ^ (h >> 15)).wrapping_mul(m);
        }
        self.r = Rng((h ^ (h >> 16)) | 1);
        self.r.u();
    }
    fn top_at(&self, x: f32, z: f32) -> f32 {
        let i = ((x - self.w.x + self.w.half) / TOP_CELL).clamp(0.0, self.tn as f32 - 1.0) as usize;
        let j = ((z - self.w.z + self.w.half) / TOP_CELL).clamp(0.0, self.tn as f32 - 1.0) as usize;
        self.top[j * self.tn + i]
    }
    /// Is there a field stone within `r` of here?
    fn near_rock(&self, x: f32, z: f32, r: f32) -> bool {
        [(0.0, 0.0), (r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)]
            .iter()
            .any(|(a, b)| {
                let cell = |v: f32, mid: f32| {
                    ((v - mid + self.w.half) / TOP_CELL).clamp(0.0, self.tn as f32 - 1.0) as usize
                };
                self.rock[cell(z + b, self.w.z) * self.tn + cell(x + a, self.w.x)]
            })
    }
    /// Raise the top inside an ellipse (half axes `ax` along `yaw`, `az` across) to `f(u, v)`,
    /// u and v in metres along the axes.
    fn stamp(&mut self, x: f32, z: f32, yaw: f32, ax: f32, az: f32, f: impl Fn(f32, f32) -> f32) {
        self.stamp_with(x, z, yaw, ax, az, |_, u, v, _| f(u, v));
    }
    /// The same; `f` also gets the cell and the top it has now.
    #[allow(clippy::too_many_arguments)]
    fn stamp_with(
        &mut self,
        x: f32,
        z: f32,
        yaw: f32,
        ax: f32,
        az: f32,
        mut f: impl FnMut(usize, f32, f32, f32) -> f32,
    ) {
        let r = ax.max(az);
        let (s, c) = yaw.sin_cos();
        let lo = |v: f32| ((v / TOP_CELL).floor().max(0.0)) as usize;
        let (ox, oz) = (x - self.w.x + self.w.half, z - self.w.z + self.w.half);
        let (i0, i1) = (lo(ox - r), lo(ox + r + TOP_CELL).min(self.tn));
        let (j0, j1) = (lo(oz - r), lo(oz + r + TOP_CELL).min(self.tn));
        for j in j0..j1 {
            for i in i0..i1 {
                let (px, pz) = self.top_centre(i, j);
                let (dx, dz) = (px - x, pz - z);
                let (u, v) = (dx * c + dz * s, dz * c - dx * s);
                if (u / ax).powi(2) + (v / az).powi(2) < 1.0 {
                    let k = j * self.tn + i;
                    let t = &mut self.top[k];
                    *t = t.max(f(k, u, v, *t));
                }
            }
        }
    }

    fn pick(&mut self, r: &Range<u32>) -> u32 {
        r.start + self.r.u() % (r.end - r.start)
    }
    #[allow(clippy::too_many_arguments)]
    fn put(&mut self, proto: u32, at: V3, x: V3, y: V3, z: V3, a: f32, sat: f32) {
        let seed = self.r.u();
        self.out.push(Piece {
            m: [
                [x.x, y.x, z.x, at.x],
                [x.y, y.y, z.y, at.y],
                [x.z, y.z, z.z, at.z],
            ],
            proto,
            seed,
            a,
            sat,
        });
    }
    /// A frame with `up` as y, turned by `yaw`.
    fn frame(up: V3, yaw: f32) -> (V3, V3, V3) {
        let f = v3(yaw.cos(), 0.0, yaw.sin());
        let z = f.cross(up).norm();
        (up.cross(z).norm(), up, z)
    }
    fn lump(&mut self, proto: u32, at: V3, r: f32, a: f32, sat: f32) {
        let up = self.r.dir();
        let (x, y, z) = Self::frame(
            if up.y.abs() > 0.99 {
                v3(1.0, 0.0, 0.0)
            } else {
                up
            },
            self.r.f() * TAU,
        );
        let q = v3(
            0.85 + 0.3 * self.r.f(),
            0.8 + 0.3 * self.r.f(),
            0.85 + 0.3 * self.r.f(),
        ) * r;
        self.put(proto, at, x * q.x, y * q.y, z * q.z, a, sat);
    }

    /// A clod let go above (x, z): it rolls downhill until the ground holds it, then stays and
    /// becomes ground for the next.
    fn drop_clod(&mut self, x: f32, z: f32, r: f32, hold: f32, a: f32) {
        let (mut x, mut z) = (x, z);
        for _ in 0..90 {
            let e = (r * 0.9).max(TOP_CELL * 1.5);
            let gx = (self.top_at(x + e, z) - self.top_at(x - e, z)) / (2.0 * e);
            let gz = (self.top_at(x, z + e) - self.top_at(x, z - e)) / (2.0 * e);
            let g = (gx * gx + gz * gz).sqrt();
            if g < hold {
                break;
            }
            x -= gx / g * e * 0.8;
            z -= gz / g * e * 0.8;
        }
        if !self.inside(x, z) {
            return;
        }
        let e = r * 0.55;
        let h = [
            self.top_at(x, z),
            self.top_at(x + e, z),
            self.top_at(x - e, z),
            self.top_at(x, z + e),
            self.top_at(x, z - e),
        ];
        let mx = h.iter().fold(f32::MIN, |m, v| m.max(*v));
        let mean = h.iter().sum::<f32>() / 5.0;
        let y = lerp(mean, mx, 0.5) + r * 0.45;
        let proto = self.pick(&self.sh.clods.clone());
        // freshly turned soil is damp inside; the finest crumbs dry first
        let fresh = if self.heap[self.column(x, z)] > 0.004 {
            0.10 + 0.25 * smooth(0.002, 0.008, r)
        } else {
            0.0
        };
        let sat = clamp(self.sat(x, z) + fresh + 0.12 * self.r.s(), 0.0, 1.0);
        self.lump(proto, v3(x, y, z), r, a, sat);
        self.stamp(x, z, 0.0, r * 0.85, r * 0.85, |u, v| {
            y + (r * r - u * u - v * v).max(0.0).sqrt() * 0.75
        });
    }

    /// The bare soil as triangles; steep faces are cut finer and broken along their normal.
    fn ground_mesh(&self) -> Mesh {
        let cell = 0.004f32;
        let n = (2.0 * self.w.half / cell) as usize;
        let (x0, z0) = (self.w.x - self.w.half, self.w.z - self.w.half);
        let h: Vec<f32> = (0..(n + 1) * (n + 1))
            .map(|k| {
                self.ground(
                    x0 + (k % (n + 1)) as f32 * cell,
                    z0 + (k / (n + 1)) as f32 * cell,
                )
            })
            .collect();
        let at = |i: usize, j: usize| h[j * (n + 1) + i];
        let mut m = Mesh::default();
        // one shared vertex per corner on easy ground
        let mut shared = vec![u32::MAX; (n + 1) * (n + 1)];
        let steep = |i: usize, j: usize| {
            let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
            let hi = a.max(b).max(c).max(d);
            let lo = a.min(b).min(c).min(d);
            hi - lo
        };
        let mut idx = [0u32; 169];
        for j in 0..n {
            for i in 0..n {
                let drop = steep(i, j);
                let cut = if drop < 0.007 {
                    1
                } else {
                    ((drop / 0.0035).ceil() as usize).min(12)
                };
                for b in 0..=cut {
                    for a in 0..=cut {
                        let corner = cut == 1;
                        let key = (j + b.min(1)) * (n + 1) + i + a.min(1);
                        if corner && shared[key] != u32::MAX {
                            idx[b * 2 + a] = shared[key];
                            continue;
                        }
                        let x = x0 + (i as f32 + a as f32 / cut as f32) * cell;
                        let z = z0 + (j as f32 + b as f32 / cut as f32) * cell;
                        let v = self.ground_vertex(x, z);
                        m.v.push(v);
                        idx[b * (cut + 1) + a] = m.v.len() as u32 - 1;
                        if corner {
                            shared[key] = m.v.len() as u32 - 1;
                        }
                    }
                }
                for b in 0..cut {
                    for a in 0..cut {
                        let k = b * (cut + 1) + a;
                        let (p, q, r, s) = (idx[k], idx[k + 1], idx[k + cut + 1], idx[k + cut + 2]);
                        m.i.extend_from_slice(&[p, r, q, q, r, s]);
                    }
                }
            }
        }
        m
    }
    /// The bare soil's surface over (x, z) and the way it faces: steep faces bulge and hollow
    /// where the soil broke away.
    fn skin(&self, x: f32, z: f32) -> (V3, V3) {
        let y = self.ground(x, z);
        let (gx, gz) = self.slope(x, z);
        let nn = v3(-gx, 1.0, -gz).norm();
        let q = v3(x, y, z);
        let wall = smooth(0.8, 2.2, (gx * gx + gz * gz).sqrt());
        let rough =
            0.0018 * vn3(q * 160.0) + wall * (0.018 * fbm3(q * 24.0, 3) + 0.012 * vn3(q * 9.0));
        (q + nn * rough, nn)
    }
    fn ground_vertex(&self, x: f32, z: f32) -> Vertex {
        let put = |x: f32, z: f32| self.skin(x, z).0;
        let q = put(x, z);
        let e = 0.0015;
        let n = (put(x, z + e) - put(x, z - e))
            .cross(put(x + e, z) - put(x - e, z))
            .norm();
        let k = self.column(x, z);
        let layer = if self.heap[k] > 0.01 {
            3.1 + 0.6 * fbm2(x * 7.0 + 31.0, z * 7.0, 2)
        } else {
            self.layer(q)
        };
        Vertex {
            pos: [q.x, q.y, q.z],
            normal: [n.x, n.y, n.z],
            uv: [layer, self.sat(x, z)],
            aux: 0.0,
        }
    }

    fn stones(&mut self) {
        for st in self.s.stones.clone() {
            if !self.inside(st.x, st.z) {
                continue;
            }
            let yaw = self.r.f() * TAU;
            let up = v3(0.05 * self.r.s(), 1.0, 0.05 * self.r.s()).norm();
            let (x, y, z) = Self::frame(up, yaw);
            // the large ones have lain longest and are round
            let proto = if st.r > 0.15 {
                let n = crate::shapes::ROUND.len();
                self.sh.stones.start + crate::shapes::ROUND[self.r.u() as usize % n]
            } else {
                self.pick(&self.sh.stones.clone())
            };
            let seat = &self.sh.seats[(proto - self.sh.stones.start) as usize];
            // stands as far out of the ground as the field says, a third or more of it buried;
            // a low one is a flatter stone, not only a deeper one
            let ground = self.ground(st.x, st.z);
            let tip = st.y + st.r * st.flat;
            let tall = clamp((tip - ground) / (0.66 * seat.rise * st.r), 0.62, 1.0);
            let foot = tip - st.r * tall * seat.rise;
            let sat = 0.4 * self.sat(st.x, st.z);
            // `a`: how high up the stone the ground reaches
            self.put(
                proto,
                v3(st.x, foot, st.z),
                x * st.r,
                y * (st.r * tall),
                z * st.r,
                (ground - foot) / tall,
                sat,
            );
            let mut on = std::mem::take(&mut self.rock);
            self.stamp_with(st.x, st.z, yaw, st.r, st.r, |i, u, v, old| {
                let lean = (x.y * u + z.y * v) / up.y;
                let y = foot + st.r * tall * seat.top.at(u / st.r, v / st.r) + lean;
                on[i] |= y > old;
                y
            });
            self.rock = on;
        }
        // small stones in and on the soil, most on the worn path
        let area = (2.0 * self.w.half).powi(2);
        for _ in 0..(area * 170.0) as usize {
            let (x, z) = self.somewhere();
            let k = self.column(x, z);
            let bare = self.moss[k] < 0.004 && self.litter[k] < 0.012;
            if !bare && self.r.f() < 0.93 {
                continue;
            }
            let r = 0.0025 + 0.020 * self.r.f().powi(5) + 0.004 * self.r.f();
            let y = self.top_at(x, z) + r * 0.15;
            let proto = self.pick(&self.sh.pebbles.clone());
            let sat = self.sat(x, z) * 0.6;
            self.lump(proto, v3(x, y, z), r, 0.0, sat);
            self.stamp(x, z, 0.0, r, r, |u, v| {
                y + (r * r - u * u - v * v).max(0.0).sqrt() * 0.8
            });
        }
    }
    /// The next random spot, the start of a new item.
    fn somewhere(&mut self) -> (f32, f32) {
        self.item += 1;
        self.luck(self.item);
        (
            self.w.x + self.r.s() * self.w.half,
            self.w.z + self.r.s() * self.w.half,
        )
    }

    /// Loose crumbs on open ground.
    fn crumbs(&mut self) {
        let area = (2.0 * self.w.half).powi(2);
        for _ in 0..(area * 30000.0) as usize {
            let (x, z) = self.somewhere();
            let k = self.column(x, z);
            if self.heap[k] > 0.004 || self.moss[k] > 0.008 {
                continue;
            }
            // little shows under a closed litter
            if self.litter[k] > 0.012 && self.r.f() < 0.9 {
                continue;
            }
            // crumbs gather in patches
            let patch = 0.35 + 0.9 * (0.5 + 0.5 * vn2(x * 9.0, z * 9.0)).powi(2);
            if self.r.f() > patch {
                continue;
            }
            let (gx, gz) = self.slope(x, z);
            if gx * gx + gz * gz > 1.2 {
                continue;
            }
            let u = self.r.f();
            let r = (0.0011 * (1.0 - 0.985 * u).powf(-0.52)).min(0.011);
            let y = self.top_at(x, z) + r * 0.25;
            let a = self.layer(v3(x, y - 0.004, z));
            let sat = clamp(self.sat(x, z) + 0.10 * self.r.s(), 0.0, 1.0);
            let proto = self.pick(&self.sh.clods.clone());
            self.lump(proto, v3(x, y, z), r, a, sat);
            if r > 0.002 {
                self.stamp(x, z, 0.0, r, r, |u, v| {
                    y + (r * r - u * u - v * v).max(0.0).sqrt() * 0.8
                });
            }
        }
    }

    /// The faces of a cut: the soil broke along its own blocks, and roots stick out.
    fn walls(&mut self) {
        let step = 0.006f32;
        let n = (2.0 * self.w.half / step) as usize;
        for c in 0..n * n {
            self.luck(c as u32);
            let x = self.w.x - self.w.half + ((c % n) as f32 + self.r.f()) * step;
            let z = self.w.z - self.w.half + ((c / n) as f32 + self.r.f()) * step;
            let k = self.column(x, z);
            if self.heap[k] > 0.004 {
                continue;
            }
            let (gx, gz) = self.slope(x, z);
            let g2 = gx * gx + gz * gz;
            if g2 < 1.0 {
                continue;
            }
            let area = step * step * (1.0 + g2).sqrt();
            // one round for blocks, one for the crumbs between them, one for roots
            for (per_m2, kind) in [(9500.0f32, 0), (70000.0, 1), (420.0, 2)] {
                let want = per_m2 * area;
                let count = want as usize + usize::from(self.r.f() < want.fract());
                for _ in 0..count {
                    let x = x + self.r.s() * step * 0.5;
                    let z = z + self.r.s() * step * 0.5;
                    let (q, nn) = self.skin(x, z);
                    let layer = self.layer(q);
                    let sat = clamp(self.sat(x, z) + 0.08 * self.r.s(), 0.0, 1.0);
                    if kind == 2 {
                        // roots thin out with depth
                        if self.r.f() < (layer - 2.0) * 0.42 {
                            continue;
                        }
                        let fine = self.r.f() < 0.82;
                        let set = if fine {
                            self.sh.rootlets.clone()
                        } else {
                            self.sh.roots.clone()
                        };
                        let proto = self.pick(&set);
                        let l = if fine {
                            0.03 + 0.09 * self.r.f()
                        } else {
                            0.05 + 0.13 * self.r.f()
                        };
                        let sag = if fine { 0.9 } else { 0.35 };
                        let d = (nn + self.r.dir() * 0.75 + v3(0.0, -sag, 0.0)).norm();
                        let (fx, fy, fz) = Self::frame(d, self.r.f() * TAU);
                        let a = self.r.f();
                        self.put(proto, q - nn * 0.004, fx * l, fy * l, fz * l, a, sat);
                        continue;
                    }
                    let r = if kind == 0 {
                        0.003 + 0.013 * self.r.f().powi(4) + 0.003 * self.r.f()
                    } else {
                        0.0013 + 0.0024 * self.r.f().powi(2)
                    };
                    let sink = if kind == 0 {
                        0.05 - 0.55 * self.r.f()
                    } else {
                        0.3
                    };
                    let proto = self.pick(&self.sh.clods.clone());
                    self.lump(proto, q + nn * (r * sink), r, layer, sat);
                }
            }
        }
        // what crumbled off lies at the foot
        let area = (2.0 * self.w.half).powi(2);
        for _ in 0..(area * 9000.0) as usize {
            let (x, z) = self.somewhere();
            let k = self.column(x, z);
            if !self.s.dug[k] || self.heap[k] > 0.004 {
                continue;
            }
            let q = v3(x, self.top_at(x, z), z);
            let up = 0.15 * self.r.f();
            let a = self.layer(v3(x, q.y + up, z));
            let r = (0.0022 * (1.0 - 0.98 * self.r.f()).powf(-0.55)).min(0.018);
            self.drop_clod(x, z, r, 0.55, a);
        }
    }

    /// A heap of turned soil, thrown clod by clod.
    fn heap(&mut self) {
        let cells: Vec<usize> = (0..self.heap.len())
            .filter(|&k| {
                let (x, z) = self.s.centre(k % self.s.n, k / self.s.n);
                self.heap[k] > 0.006 && self.inside(x, z)
            })
            .collect();
        if cells.is_empty() {
            return;
        }
        let area = cells.len() as f32 * self.s.cell * self.s.cell;
        let mid = cells.iter().fold((0.0, 0.0), |m, &k| {
            let (x, z) = self.s.centre(k % self.s.n, k / self.s.n);
            (m.0 + x / cells.len() as f32, m.1 + z / cells.len() as f32)
        });
        // each round throws one clod on every cell, so a growing heap keeps what lies there
        let each = 95000.0 * self.s.cell * self.s.cell;
        let rounds = each.ceil() as usize;
        for c in 0..rounds * cells.len() {
            let (round, k) = (c / cells.len(), cells[c % cells.len()]);
            self.luck((round * self.heap.len() + k) as u32);
            if self.r.f() * rounds as f32 > each {
                continue;
            }
            let (mut x, mut z) = self.s.centre(k % self.s.n, k / self.s.n);
            x += self.r.s() * self.s.cell;
            z += self.r.s() * self.s.cell;
            // some fly past the foot
            if self.r.f() < 0.07 {
                let f = 1.0 + 0.55 * self.r.f().powi(2) + 0.08;
                x = mid.0 + (x - mid.0) * f;
                z = mid.1 + (z - mid.1) * f;
            }
            // sizes follow a power law; lumps come early, the fines sift down between them
            let late = (round as f32 + self.r.f()) / rounds as f32;
            let u = self.r.f();
            let cap = lerp(0.036, 0.016, smooth(0.0, 0.75, late));
            let r = (0.0019 * (1.0 - 0.9985 * u).powf(-0.47)).min(cap);
            // small crumbs hold on a steeper face than big clods, which roll to the foot
            let hold = lerp(0.95, 0.50, smooth(0.003, 0.022, r)) * (0.85 + 0.3 * self.r.f());
            let a = self.heap_layer(x, z);
            self.drop_clod(x, z, r, hold, a);
        }
        // turves: humus slabs with their moss still on, leaves and roots dug up with the rest
        for c in 0..(area * 9.0) as usize + 2 {
            self.luck(0x4000_0000 + c as u32);
            let k = cells[self.r.u() as usize % cells.len()];
            let (x, z) = self.s.centre(k % self.s.n, k / self.s.n);
            let r = 0.028 + 0.030 * self.r.f();
            let up = (v3(0.0, 0.8, 0.0) + self.r.dir()).norm();
            let (fx, fy, fz) = Self::frame(up, self.r.f() * TAU);
            let at = v3(x, self.top_at(x, z) + r * 0.25, z);
            let proto = self.pick(&self.sh.clods.clone());
            self.put(proto, at, fx * r, fy * (r * 0.5), fz * (r * 0.85), 2.1, 0.3);
            for _ in 0..34 {
                let an = self.r.f() * TAU;
                let q = self.r.f().sqrt() * r * 0.78;
                let foot = at + fx * (q * an.cos()) + fz * (q * an.sin() * 0.85) + fy * (r * 0.36);
                let (tx, ty, tz) = Self::frame(up, self.r.f() * TAU);
                let set = self.sh.cushion.clone();
                let proto = self.pick(&set);
                let s = 0.0085;
                let a = 0.3 + 0.5 * self.r.f();
                self.put(proto, foot, tx * s, ty * (s * 1.2), tz * s, a, 0.3);
            }
        }
        for c in 0..(area * 70.0) as usize {
            self.luck(0x5000_0000 + c as u32);
            let k = cells[self.r.u() as usize % cells.len()];
            let (x, z) = self.s.centre(k % self.s.n, k / self.s.n);
            let at = v3(x, self.top_at(x, z) - 0.004, z);
            let d = (v3(0.0, 0.5, 0.0) + self.r.dir()).norm();
            let (fx, fy, fz) = Self::frame(d, self.r.f() * TAU);
            let l = 0.03 + 0.09 * self.r.f();
            let set = if self.r.f() < 0.7 {
                self.sh.rootlets.clone()
            } else {
                self.sh.roots.clone()
            };
            let proto = self.pick(&set);
            let a = self.r.f();
            self.put(proto, at, fx * l, fy * l, fz * l, a, 0.3);
        }
        for c in 0..(area * 45.0) as usize {
            self.luck(0x6000_0000 + c as u32);
            let k = cells[self.r.u() as usize % cells.len()];
            let (x, z) = self.s.centre(k % self.s.n, k / self.s.n);
            let at = v3(x, self.top_at(x, z) - 0.002, z);
            let up = (v3(0.0, 1.0, 0.0) + self.r.dir() * 0.9).norm();
            let (fx, fy, fz) = Self::frame(up, self.r.f() * TAU);
            let l = 0.025 + 0.035 * self.r.f();
            let set = self.sh.pressed.clone();
            let proto = self.pick(&set);
            let a = 0.6 + 0.4 * self.r.f();
            self.put(proto, at, fx * l, fy * l, fz * l, a, 0.35);
        }
    }

    /// Tufts of moss over the moss chart and up the stones.
    fn moss(&mut self) {
        let step = 0.0068f32;
        let n = (2.0 * self.w.half / step) as usize;
        // the ground before any moss: tufts stand on that, not on each other
        let floor = self.top.clone();
        for c in 0..n * n {
            self.luck(c as u32);
            let x = self.w.x - self.w.half + ((c % n) as f32 + self.r.f()) * step;
            let z = self.w.z - self.w.half + ((c / n) as f32 + self.r.f()) * step;
            let k = self.column(x, z);
            if self.heap[k] > 0.004 {
                continue;
            }
            // the mat gives out in ragged tongues and islands
            let ragged = 0.007 * fbm2(x * 26.0, z * 26.0, 3) + 0.004 * vn2(x * 90.0, z * 90.0);
            let mut t = self.spline(&self.moss, x, z) + ragged;
            let ground = self.ground(x, z);
            let ti = ((x - self.w.x + self.w.half) / TOP_CELL).clamp(0.0, self.tn as f32 - 1.0);
            let tj = ((z - self.w.z + self.w.half) / TOP_CELL).clamp(0.0, self.tn as f32 - 1.0);
            let ti = tj as usize * self.tn + ti as usize;
            let on_stone = self.rock[ti] && floor[ti] > ground + 0.004;
            if on_stone {
                // stones mossed over from the damp side up
                let e = 0.01;
                let gx = (self.top_at(x + e, z) - self.top_at(x - e, z)) / (2.0 * e);
                let gz = (self.top_at(x, z + e) - self.top_at(x, z - e)) / (2.0 * e);
                let m = 0.55 * fbm2(x * 5.0 + 9.0, z * 5.0, 3) - 0.03 - 0.25 * gx - 0.1 * gz;
                t = 0.020
                    * smooth(0.02, 0.22, m + 0.10 * vn2(x * 60.0, z * 60.0))
                    * smooth(1.15, 0.55, (gx * gx + gz * gz).sqrt());
            }
            if t < 0.0055 {
                continue;
            }
            let y = {
                let f = floor[ti];
                if on_stone { f } else { ground.max(f - 0.004) }
            };
            let (gx, gz) = if on_stone {
                let e = 0.008;
                (
                    (self.top_at(x + e, z) - self.top_at(x - e, z)) / (2.0 * e),
                    (self.top_at(x, z + e) - self.top_at(x, z - e)) / (2.0 * e),
                )
            } else {
                self.slope(x, z)
            };
            if gx * gx + gz * gz > 9.0 {
                continue;
            }
            // cushions: domes a few centimetres across with seams between them
            let dome = 1.0 - (vn2(x * 17.0 + 2.0, z * 17.0) * 1.35).abs().min(1.0);
            let t = t.min(0.021) * (0.50 + 0.75 * dome);
            let who = fbm2(x * 2.6 + 11.0, z * 2.6, 3) + 0.10 * self.r.s();
            let old = clamp(
                0.38 + 0.9 * fbm2(x * 3.7, z * 3.7 + 5.0, 3) + 0.30 * self.r.s() - 0.25 * dome,
                0.0,
                1.0,
            );
            let (set, wide, tall, keep) = if who > 0.06 || on_stone {
                (self.sh.feather.clone(), 0.0135, 0.85, 0.52)
            } else if who > -0.16 {
                (self.sh.cushion.clone(), 0.0088, 1.0, 1.0)
            } else {
                (self.sh.star.clone(), 0.0118, 1.25, 0.62)
            };
            if self.r.f() > keep {
                continue;
            }
            let up = v3(
                -gx * 0.7 + 0.12 * self.r.s(),
                1.0,
                -gz * 0.7 + 0.12 * self.r.s(),
            )
            .norm();
            // cushions comb roughly one way, the others stand every way
            let yaw = if set == self.sh.cushion {
                2.0 * fbm2(x * 3.0, z * 3.0, 2) * PI + 0.7 * self.r.s()
            } else {
                self.r.f() * TAU
            };
            let (fx, fy, fz) = Self::frame(up, yaw);
            let wd = wide * (0.8 + 0.45 * self.r.f());
            let h = (t * tall * (0.8 + 0.4 * self.r.f())).min(wd * 2.1);
            let proto = self.pick(&set);
            let sat = clamp(self.sat(x, z) + 0.05 * self.r.s(), 0.0, 1.0);
            // stands in the soil a little; a tall mat hides its brown feet
            let at = v3(x, y - 0.001, z);
            self.put(proto, at, fx * wd, fy * h, fz * wd, old, sat);
            self.stamp(x, z, 0.0, step, step, |_, _| y + h * 0.72);
        }
    }

    /// Rest a flat thing of half size `ax` x `az` on what lies there: height of its middle and
    /// its upward direction.
    fn rest(&self, x: f32, z: f32, yaw: f32, ax: f32, az: f32) -> (f32, V3) {
        let (s, c) = yaw.sin_cos();
        let mut h = [0.0f32; 9];
        let (mut sm, mut su, mut sv) = (0.0, 0.0, 0.0);
        for (q, hq) in h.iter_mut().enumerate() {
            let (u, v) = ((q % 3) as f32 - 1.0, (q / 3) as f32 - 1.0);
            let (du, dv) = (u * ax * 0.8, v * az * 0.8);
            *hq = self.top_at(x + du * c - dv * s, z + du * s + dv * c);
            sm += *hq / 9.0;
            su += u * *hq;
            sv += v * *hq;
        }
        let gu = clamp(su / (6.0 * ax * 0.8), -1.3, 1.3);
        let gv = clamp(sv / (6.0 * az * 0.8), -1.3, 1.3);
        let mut over = 0.0f32;
        for (q, hq) in h.iter().enumerate() {
            let (u, v) = ((q % 3) as f32 - 1.0, (q / 3) as f32 - 1.0);
            over = over.max(hq - (sm + gu * u * ax * 0.8 + gv * v * az * 0.8));
        }
        let up = v3(-(gu * c - gv * s), 1.0, -(gu * s + gv * c)).norm();
        (sm + 0.6 * over, up)
    }

    /// Leaf litter, oldest first: rotten scraps, then pressed brown leaves, then this autumn's.
    fn leaves(&mut self) {
        let area = (2.0 * self.w.half).powi(2);
        // (per m^2 in closed litter, on moss, on bare path, decay from, to, crisp)
        let ages = [
            (520.0f32, 14.0f32, 40.0f32, 0.72f32, 1.0f32, false),
            (520.0, 22.0, 45.0, 0.35, 0.75, false),
            (420.0, 30.0, 34.0, 0.0, 0.45, true),
        ];
        for (dense, moss, bare, d0, d1, crisp) in ages {
            let peak = dense.max(moss).max(bare) * 1.3;
            for _ in 0..(area * peak) as usize {
                let (x, z) = self.somewhere();
                let k = self.column(x, z);
                if self.s.dug[k] && self.r.f() < 0.96 {
                    continue;
                }
                if self.heap[k] > 0.004 && self.r.f() < 0.97 {
                    continue;
                }
                let lit = self.spline(&self.litter, x, z);
                let cover = smooth(0.004, 0.018, lit + 0.006 * fbm2(x * 12.0, z * 12.0, 2));
                let on_moss = self.moss[k] > 0.006;
                let open = if on_moss { moss } else { bare };
                // the wind leaves them in drifts
                let drift = 0.35 + 1.3 * (0.5 + 0.5 * vn2(x * 4.0 + 7.0, z * 4.0));
                if self.r.f() * peak > lerp(open * drift, dense, cover) {
                    continue;
                }
                let set = if crisp {
                    self.sh.crisp.clone()
                } else {
                    self.sh.pressed.clone()
                };
                let proto = self.pick(&set);
                let l = lerp(0.036, 0.082, self.r.f().powf(1.2));
                let yaw = self.r.f() * TAU;
                let (y, mut up) = self.rest(x, z, yaw, l * 0.42, l * 0.22);
                // a leaf slides off the steep side of a stone
                if up.y < 0.80 && self.near_rock(x, z, l * 0.45) {
                    continue;
                }
                let tilt = if crisp { 0.34 } else { 0.10 };
                up = (up + v3(self.r.s(), 0.0, self.r.s()) * tilt).norm();
                let (fx, fy, fz) = Self::frame(up, yaw);
                let flip = self.r.f() < 0.38;
                let decay = lerp(d0, d1, self.r.f());
                let sat = clamp(
                    self.sat(x, z) * lerp(0.35, 1.2, decay) + 0.05 * self.r.s(),
                    0.0,
                    1.0,
                );
                let lift = if flip {
                    0.03 * l
                } else {
                    -self.low[proto as usize] * l * 0.45
                };
                let at = v3(x, y + lift + 0.0006, z);
                let sgn = if flip { -1.0 } else { 1.0 };
                self.put(
                    proto,
                    at,
                    fx * l,
                    fy * (l * sgn),
                    fz * (l * sgn),
                    decay,
                    sat,
                );
                let (gu, gv) = (
                    fx.y / fx.x.hypot(fx.z).max(0.2),
                    fz.y / fz.x.hypot(fz.z).max(0.2),
                );
                let gv = -gv;
                self.stamp(x, z, yaw, l * 0.42, l * 0.20, |u, v| {
                    y + 0.0016 + u * gu + v * gv * 0.6
                });
            }
        }
    }

    fn twigs(&mut self, share: f32) {
        let area = (2.0 * self.w.half).powi(2);
        for _ in 0..(area * 34.0 * share) as usize {
            let (x, z) = self.somewhere();
            let k = self.column(x, z);
            if self.s.dug[k] || self.heap[k] > 0.004 {
                continue;
            }
            let l = 0.04 + 0.34 * self.r.f().powi(3);
            let yaw = self.r.f() * TAU;
            let (y, up) = self.rest(x, z, yaw, l * 0.5, 0.012);
            let (fx, fy, fz) = Self::frame(up, yaw);
            // long ones are stouter, but not in step with their length
            let fat = l.powf(0.75) * 0.75 * (0.6 + 0.6 * self.r.f());
            let proto = self.pick(&self.sh.twigs.clone());
            let sat = self.sat(x, z) * 0.7;
            let a = self.r.f();
            self.put(
                proto,
                v3(x, y + 0.012 * fat, z),
                fx * l,
                fy * fat,
                fz * fat,
                a,
                sat,
            );
            let rr = 0.015 * fat;
            let slope = fx.y / fx.x.hypot(fx.z).max(0.2);
            self.stamp(x, z, yaw, l * 0.48, rr.max(TOP_CELL * 1.2), |u, _| {
                y + rr + slope * u
            });
        }
    }

    /// Bits of leaf, bud scales and bark that end up everywhere.
    fn scraps(&mut self) {
        let area = (2.0 * self.w.half).powi(2);
        for _ in 0..(area * 2600.0) as usize {
            let (x, z) = self.somewhere();
            let k = self.column(x, z);
            if (self.s.dug[k] || self.heap[k] > 0.004) && self.r.f() < 0.93 {
                continue;
            }
            if self.moss[k] > 0.006 && self.r.f() < 0.55 {
                continue;
            }
            let l = 0.003 + 0.013 * self.r.f().powi(2);
            let yaw = self.r.f() * TAU;
            let (y, up) = self.rest(x, z, yaw, l * 0.5, l * 0.4);
            let up = (up + self.r.dir() * 0.35).norm();
            let (fx, fy, fz) = Self::frame(up, yaw);
            let proto = self.pick(&self.sh.scraps.clone());
            let a = 0.25 + 0.75 * self.r.f();
            let sat = self.sat(x, z);
            self.put(proto, v3(x, y + 0.0008, z), fx * l, fy * l, fz * l, a, sat);
        }
    }

    fn sorrel(&mut self) {
        let area = (2.0 * self.w.half).powi(2);
        for _ in 0..(area * 60.0) as usize {
            let (x, z) = self.somewhere();
            let k = self.column(x, z);
            // small colonies in thin moss and at its edge
            let here = fbm2(x * 1.9 + 40.0, z * 1.9, 2) > 0.13;
            if !here || self.moss[k] < 0.003 || self.s.dug[k] || self.heap[k] > 0.0 {
                continue;
            }
            for _ in 0..3 {
                let (x, z) = (x + 0.03 * self.r.s(), z + 0.03 * self.r.s());
                let h = 0.030 + 0.030 * self.r.f();
                let up = v3(0.2 * self.r.s(), 1.0, 0.2 * self.r.s()).norm();
                let (fx, fy, fz) = Self::frame(up, self.r.f() * TAU);
                let y = self.ground(x, z);
                let proto = self.pick(&self.sh.sorrel.clone());
                let a = self.r.f();
                let w = 0.034 + 0.008 * self.r.f();
                self.put(proto, v3(x, y, z), fx * w, fy * h, fz * w, a, 0.2);
            }
        }
    }
}
