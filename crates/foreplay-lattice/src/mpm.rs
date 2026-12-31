// SPDX-License-Identifier: MPL-2.0
//! The MLS-MPM bubble that snow and sand share (Hu et al. 2018, APIC transfer after Jiang et al. 2015).
//!
//! A bubble is a small grid that wakes where something is touched, solves for a few seconds, then
//! hands its mass back to the ground's heightfield. What the stuff is made of is a [`Material`]: it
//! gives each particle's stress to the grid and lets the particle yield after it moves. Snow (packing
//! with hardening) and sand (friction with cohesion from moisture) are two materials on one solver,
//! and each gives exactly the bits its own solver gave before.
use crate::mat3::*;
use crate::util::*;

/// What a bubble is filled with: how a particle pushes on the grid, and how it yields.
pub trait Material: Sync + Send {
    /// What each particle carries for this material (hardening, moisture, bonds...).
    type State: Copy + Send + Sync + std::fmt::Debug;
    /// Coulomb friction against ground, hands and built walls.
    const FRICTION: f32;
    /// Fastest sound speed in the stuff, over the bubble's `sound`; sets the stable step.
    const STIFF: f32;
    /// A new particle's state, from the one number `Bubble::add` is given.
    fn fresh(&self, init: f32) -> Self::State;
    /// Kirchhoff stress, as a scale and a matrix: the grid is pushed by `s * st`.
    fn stress(&self, p: &Particle<Self::State>, sound: f32) -> (f32, M3);
    /// After the move: deform by `t` (I + dt grad v), then let the particle yield.
    fn plastic(&self, p: &mut Particle<Self::State>, t: &M3, dt: f32);
    /// Value noise for the weak planes lumps part along. Crates checked against a browser version
    /// that took the noise corners one at a time return [`crate::util::plain::vn3`].
    #[inline(always)]
    fn noise(&self, p: V3) -> f32 {
        vn3(p)
    }
    /// The particle went non-finite and is put back at rest.
    fn calm(&self, _s: &mut Self::State) {}
}

/// Particles are sorted into columns of B x B cells so that columns that do not touch run at once.
const B: usize = 4;
/// Runs of particles that fill their own copy of a clump's grid box (see `Bubble::step`).
const RUNS: usize = 8;
#[derive(Clone, Copy, Debug)]
pub struct Particle<S> {
    pub x: V3,
    pub v: V3,
    pub c: M3,
    pub f: M3,
    pub kg: f32,
    pub vol: f32,
    pub weak: f32, // spatially coherent strength, so that lumps part along weak planes
    pub dens: f32, // grid density relative to rest, for rendering
    pub still: f32,
    /// what the material keeps per particle
    pub m: S,
}
/// Moving collider: capsule a-b with radius r and velocity v; `inv` keeps snow inside (a cupped hand).
#[derive(Clone, Copy, Debug, Default)]
pub struct Capsule {
    pub a: V3,
    pub b: V3,
    pub r: f32,
    pub v: V3,
    pub stick: f32,
}

#[derive(Debug)]
pub struct Bubble<M: Material> {
    /// grid nodes along x, y, z
    pub n: [usize; 3],
    pub max: usize,
    /// particle spacing against the browser version's; stiffness in pascals stays the same
    pub flow: f32,
    pub parallel: bool,
    pub dx: f32,
    pub org: V3,
    pub p: Vec<Particle<M::State>>,
    gv: Vec<[f32; 4]>, // xyz momentum or velocity, w mass
    bx: [usize; 6],
    order: Vec<u32>, // particles sorted by column
    start: Vec<u32>,
    at: Vec<u32>,             // reusable counting-sort write cursors
    layers: Vec<usize>,       // reusable z-layer work list for parallel dispatch
    buckets: [Vec<usize>; 4], // reusable 2x2 colour-bucket lists
    cols: Vec<(f32, V3)>,     // terrain height and normal per grid column
    sol: Vec<f32>, // distance to built snow per node, looked up once per frame (NaN: not yet)
    sol_dirty: [usize; 6], // union box of nodes written into `sol` since the last `new_frame`
    part: Vec<Vec<[f32; 4]>>, // a clump's share of the grid per run of particles, summed after
    /// what it is made of
    pub m: M,
    pub sound: f32,
    pub cfl: f32,
    pub friction: f32,
    pub awake: bool,
    pub age: f32,
    pub substeps: u32,
}
impl<M: Material> Bubble<M> {
    pub fn new(n: [usize; 3], max: usize, flow: f32, parallel: bool, m: M) -> Bubble<M> {
        let [gx, gy, gz] = n;
        Bubble {
            n,
            max,
            flow,
            parallel,
            order: vec![],
            start: vec![],
            at: vec![],
            layers: vec![],
            buckets: [vec![], vec![], vec![], vec![]],
            dx: 0.05,
            org: v3(0.0, 0.0, 0.0),
            p: Vec::with_capacity(max),
            gv: vec![[0.0; 4]; gx * gy * gz],
            bx: [0; 6],
            cols: vec![(0.0, v3(0.0, 1.0, 0.0)); gx * gz],
            sol: vec![],
            sol_dirty: [gx, 0, gy, 0, gz, 0],
            part: vec![],
            m,
            sound: 4.75,
            cfl: 0.8,
            friction: M::FRICTION,
            awake: false,
            age: 0.0,
            substeps: 0,
        }
    }
    pub fn wake(&mut self, c: V3, dx: f32) {
        let [gx, gy, gz] = self.n;
        self.dx = dx;
        self.org = v3(
            c.x - gx as f32 * dx * 0.5,
            c.y - gy as f32 * dx * 0.38,
            c.z - gz as f32 * dx * 0.5,
        );
        self.sound = 95.0 * dx / self.flow; // softer at glove scale, so the step stays the same
        self.awake = true;
        self.age = 0.0;
    }
    pub fn holds(&self, p: V3) -> bool {
        let [gx, gy, gz] = self.n;
        let g = (p - self.org) * (1.0 / self.dx);
        let m = 4.0;
        g.x > m
            && g.y > m
            && g.z > m
            && g.x < gx as f32 - m
            && g.y < gy as f32 - m
            && g.z < gz as f32 - m
    }
    /// One particle of `kg` at density `rho`; `init` is the material's own number (see [`Material::fresh`]).
    pub fn add(&mut self, x: V3, v: V3, kg: f32, rho: f32, init: f32) -> bool {
        if self.p.len() >= self.max || !self.holds(x) {
            return false;
        }
        let s = 0.9 / (self.dx * 3.2);
        let n = self.m.noise(x * s) * 0.7 + self.m.noise(x * (s * 2.3) + v3(5.0, 1.0, 2.0)) * 0.5;
        self.awake = true;
        self.p.push(Particle {
            x,
            v,
            c: [0.0; 9],
            f: I3,
            kg,
            vol: kg / rho,
            weak: clamp(1.0 + 0.85 * n, 0.12, 1.9),
            dens: 1.0,
            still: 0.0,
            m: self.m.fresh(init),
        });
        true
    }
    /// Forget last frame's distances to built solids. Without it the distance is asked of every node.
    pub fn new_frame(&mut self) {
        let [gx, gy, gz] = self.n;
        let total = gx * gy * gz;
        if self.sol.len() != total {
            self.sol.clear();
            self.sol.resize(total, f32::NAN);
        } else {
            let d = self.sol_dirty;
            for k in d[4]..d[5] {
                let kz = k * gy;
                for j in d[2]..d[3] {
                    let row = (kz + j) * gx;
                    self.sol[row + d[0]..row + d[1]].fill(f32::NAN);
                }
            }
        }
        self.sol_dirty = [gx, 0, gy, 0, gz, 0];
    }
    pub fn dt_max(&self) -> f32 {
        // `cfl` is measured by each material's mpm_is_stable_at_the_shipping_step
        (self.cfl * self.dx / (self.sound * M::STIFF)).min(0.0042)
    }
    /// Grid box the particles can touch during one frame (a substep moves them half a cell at most).
    pub fn reach(&self) -> ([usize; 3], [usize; 3]) {
        let [gx, gy, gz] = self.n;
        let (mut lo, mut hi) = (v3(1e9, 1e9, 1e9), v3(-1e9, -1e9, -1e9));
        for p in &self.p {
            lo = v3(lo.x.min(p.x.x), lo.y.min(p.x.y), lo.z.min(p.x.z));
            hi = v3(hi.x.max(p.x.x), hi.y.max(p.x.y), hi.z.max(p.x.z));
        }
        if self.p.is_empty() {
            return ([0; 3], [0; 3]);
        }
        let i = 1.0 / self.dx;
        let (l, h) = ((lo - self.org) * i, (hi - self.org) * i);
        let a = |q: f32| (q - 4.0).max(0.0) as usize;
        let b = |q: f32, n: usize| ((q + 5.0).max(0.0) as usize).min(n);
        (
            [a(l.x), a(l.y), a(l.z)],
            [b(h.x, gx), b(h.y, gy), b(h.z, gz)],
        )
    }
    /// Refresh terrain columns once per frame.
    #[inline(never)]
    pub fn sample_ground<F: Fn(f32, f32) -> (f32, V3)>(&mut self, f: F) {
        let gx = self.n[0];
        // only below the snow, and as far as it can get within one frame
        let (lo, hi) = self.reach();
        for k in lo[2]..hi[2] {
            for i in lo[0]..hi[0] {
                self.cols[k * gx + i] = f(
                    self.org.x + i as f32 * self.dx,
                    self.org.z + k as f32 * self.dx,
                );
            }
        }
    }
    /// One explicit step: particles to grid, forces and contact on the grid, grid to particles.
    #[inline(never)]
    pub fn step<S: Fn(V3) -> f32 + Sync, G: Fn(V3) -> V3 + Sync>(
        &mut self,
        dt: f32,
        caps: &[Capsule],
        solid: S,
        grad: G,
        has_solid: bool,
    ) {
        let [gx, gy, gz] = self.n;
        let (dx, inv) = (self.dx, 1.0 / self.dx);
        // clear and visit only the box that holds particles
        let b0 = self.bx;
        for k in b0[4]..b0[5] {
            for j in b0[2]..b0[3] {
                self.gv[(k * gy + j) * gx + b0[0]..(k * gy + j) * gx + b0[1]].fill([0.0; 4]);
            }
        }
        if self.p.is_empty() || gx < 4 || gy < 4 || gz < 4 {
            // the last grain has left (or the grid is too small for the stencil + 3-node wall margin)
            self.bx = [0; 6];
            self.age += dt;
            return;
        }
        let mut nb = [gx, 0, gy, 0, gz, 0];
        for p in &self.p {
            let [bx, by, bz] = base(p.x, self.org, inv, self.n);
            nb = [
                nb[0].min(bx),
                nb[1].max(bx + 3),
                nb[2].min(by),
                nb[3].max(by + 3),
                nb[4].min(bz),
                nb[5].max(bz + 3),
            ];
        }
        let sim = Scatter {
            dt,
            dx,
            inv,
            org: self.org,
            m: &self.m,
            sound: self.sound,
            n: self.n,
            sy: gx,
            sz: gx * gy,
        };
        let gv = Nodes(self.gv.as_mut_ptr());
        let gv_len = self.gv.len();
        let (bw, bh, bd) = (nb[1] - nb[0], nb[3] - nb[2], nb[5] - nb[4]);
        let boxed = bw * bh * bd;
        if self.parallel && self.p.len() > 600 && boxed * RUNS <= self.p.len() * 64 {
            // A clump (a ball in the glove, a fresh scoop) fills only a few columns, so colouring would
            // leave most cores idle. Instead each of RUNS fixed runs of particles fills its own copy of
            // the clump's box, and the copies are summed node by node in run order. Runs are cut the
            // same way on any number of cores, so the answer does not depend on them.
            if self.part.len() < RUNS {
                self.part.resize(RUNS, vec![]);
            }
            let off = [nb[0], nb[2], nb[4]];
            let run = self.p.len().div_ceil(RUNS);
            let p = &self.p;
            slices(true, &mut self.part[..RUNS], 1, |r, part| {
                let part = &mut part[0];
                part.clear();
                part.resize(boxed, [0.0; 4]);
                let q = Nodes(part.as_mut_ptr());
                for p in p.iter().skip(r * run).take(run) {
                    // SAFETY: this run's own copy, sized to `boxed` and bounds-checked inside `put_in`.
                    unsafe { sim.put_in(p, q, off, bw, bh, bw * bh, boxed) }
                }
            });
            let part = &self.part[..RUNS];
            self.layers.clear();
            self.layers.extend(0..bd);
            let gv = &gv;
            each(true, &self.layers, |&z| {
                for y in 0..bh {
                    let at = (z * bh + y) * bw;
                    let row = ((nb[4] + z) * gy + nb[2] + y) * gx + nb[0];
                    for x in 0..bw {
                        let mut s = [0.0f32; 4];
                        for c in part {
                            let n = c[at + x];
                            s = [s[0] + n[0], s[1] + n[1], s[2] + n[2], s[3] + n[3]];
                        }
                        // SAFETY: each layer of the box belongs to one worker.
                        unsafe { *gv.0.add(row + x) = s }
                    }
                }
            });
        } else if self.parallel {
            // Counting sort into columns; a column writes two nodes past its edge, so columns of one
            // colour of a 2 x 2 pattern never meet. Inside a column the order is the particles' own.
            let (cx, cz) = (gx.div_ceil(B), gz.div_ceil(B));
            self.start.clear();
            self.start.resize(cx * cz + 1, 0);
            self.order.resize(self.p.len(), 0);
            for (i, p) in self.p.iter().enumerate() {
                let [bx, _, bz] = base(p.x, sim.org, inv, sim.n);
                let c = bz / B * cx + bx / B;
                self.order[i] = c as u32;
                self.start[c + 1] += 1;
            }
            for i in 0..cx * cz {
                self.start[i + 1] += self.start[i];
            }
            self.at.clear();
            self.at.extend_from_slice(&self.start);
            // Scatter particle indices into `self.buckets`-ordered `self.layers`? Use `self.layers`
            // as temporary index buffer so each particle's column is computed only once!
            self.layers.resize(self.p.len(), 0);
            for (i, &c) in self.order.iter().enumerate() {
                let c = c as usize;
                let dst = self.at[c] as usize;
                self.layers[dst] = i;
                self.at[c] = (dst + 1) as u32;
            }
            for (dst, &src) in self.order.iter_mut().zip(&self.layers) {
                *dst = src as u32;
            }
            for b in &mut self.buckets {
                b.clear();
            }
            for z in 0..cz {
                let c_row = (z & 1) * 2;
                let row_start = z * cx;
                for x in 0..cx {
                    let c = row_start + x;
                    if self.start[c] < self.start[c + 1] {
                        self.buckets[c_row + (x & 1)].push(c);
                    }
                }
            }
            let (p, order, start) = (&self.p, &self.order, &self.start);
            for list in &self.buckets {
                each(p.len() > 600, list, |&c| {
                    for &i in &order[start[c] as usize..start[c + 1] as usize] {
                        // SAFETY: columns running together are B >= 3 cells apart, so their nodes differ.
                        unsafe { sim.put(&p[i as usize], gv, gv_len) }
                    }
                });
            }
        } else {
            for p in &self.p {
                // SAFETY: one particle at a time.
                unsafe { sim.put(p, gv, gv_len) }
            }
        }
        // grid: gravity and colliders
        self.bx = nb;
        let mu = self.friction;
        let (org, cols) = (self.org, &self.cols);
        let sol = Dist(self.sol.as_mut_ptr());
        let cached = self.sol.len() == gx * gy * gz;
        if has_solid && cached {
            self.sol_dirty = [
                self.sol_dirty[0].min(nb[0]),
                self.sol_dirty[1].max(nb[1]),
                self.sol_dirty[2].min(nb[2]),
                self.sol_dirty[3].max(nb[3]),
                self.sol_dirty[4].min(nb[4]),
                self.sol_dirty[5].max(nb[5]),
            ];
        }
        let lim = dx / dt * 0.45;
        let lim = if lim.is_finite() && lim >= 0.0 {
            lim
        } else {
            f32::INFINITY
        };
        let par = self.parallel && self.p.len() > 600;
        let grid_layer = |k: usize| {
            let (gv, sol) = (gv, sol);
            for j in nb[2]..nb[3] {
                for i in nb[0]..nb[1] {
                    let id = (k * gy + j) * gx + i;
                    // SAFETY: each layer of the grid belongs to one worker, and `nb` is within `n`.
                    let node = unsafe { &mut *gv.0.add(id) };
                    let m = node[3];
                    if !(m > 1e-9) {
                        continue;
                    }
                    let im = 1.0 / m;
                    let mut v = v3(node[0] * im, node[1] * im - 9.81 * dt, node[2] * im);
                    let x = org + v3(i as f32, j as f32, k as f32) * dx;
                    let (gh, gn) = cols[k * gx + i];
                    if x.y < gh {
                        v = slide(v, v3(0.0, 0.0, 0.0), gn, mu, 0.0);
                    }
                    for c in caps {
                        let ab = c.b - c.a;
                        let t = clamp((x - c.a).dot(ab) / ab.dot(ab).max(1e-9), 0.0, 1.0);
                        let d = x - (c.a + ab * t);
                        let l = d.len();
                        if l < c.r + dx * 0.35 {
                            v = slide(v, c.v, d.norm(), mu, c.stick);
                        }
                    }
                    if has_solid {
                        let s = if cached {
                            // SAFETY: as for the node; `new_frame` sized this list to the grid.
                            let s = unsafe { &mut *sol.0.add(id) };
                            if s.is_nan() {
                                *s = solid(x);
                            }
                            *s
                        } else {
                            solid(x)
                        };
                        if s < dx * 0.2 {
                            v = slide(v, v3(0.0, 0.0, 0.0), grad(x), mu, 0.0);
                        }
                    }
                    if !v3_finite(v) {
                        v = v3(0.0, 0.0, 0.0);
                    }
                    if i < 3 || i > gx.saturating_sub(4) {
                        v.x = 0.0;
                    }
                    if j < 3 {
                        v.y = v.y.max(0.0);
                    }
                    if j > gy.saturating_sub(4) {
                        v.y = v.y.min(0.0);
                    }
                    if k < 3 || k > gz.saturating_sub(4) {
                        v.z = 0.0;
                    }
                    *node = [
                        clamp(v.x, -lim, lim),
                        clamp(v.y, -lim, lim),
                        clamp(v.z, -lim, lim),
                        m,
                    ];
                }
            }
        };
        if par {
            self.layers.clear();
            self.layers.extend(nb[4]..nb[5]);
            each(true, &self.layers, |&k| grid_layer(k));
        } else {
            for k in nb[4]..nb[5] {
                grid_layer(k);
            }
        }
        // grid to particles
        let grid = &self.gv;
        let mid = v3(gx as f32 * dx, gy as f32 * dx, gz as f32 * dx) * 0.5;
        slices(par, &mut self.p, 256, |_, ps| {
            for p in ps {
                gather_one(p, grid, &sim, [gx, gy, gz], mid);
            }
        });
        self.age += dt;
    }
    pub fn energy(&self) -> f32 {
        self.p.iter().map(|p| 0.5 * p.kg * p.v.dot(p.v)).sum()
    }
    pub fn mass(&self) -> f32 {
        self.p.iter().map(|p| p.kg).sum()
    }
}
#[derive(Clone, Copy)]
struct Nodes(*mut [f32; 4]);
// SAFETY: an address. Every use says why no two workers reach the same node.
unsafe impl Send for Nodes {}
// SAFETY: as above.
unsafe impl Sync for Nodes {}
#[derive(Clone, Copy)]
struct Dist(*mut f32);
// SAFETY: as for `Nodes`.
unsafe impl Send for Dist {}
// SAFETY: as for `Nodes`.
unsafe impl Sync for Dist {}

/// Sets bit 31 iff `x` is non-finite (`NaN` or `±Inf`), zero branches.
#[inline(always)]
fn nonfinite_bit(x: f32) -> u32 {
    (x.to_bits() & 0x7f80_0000).wrapping_add(0x0080_0000)
}
#[inline(always)]
fn v3_finite(v: V3) -> bool {
    ((nonfinite_bit(v.x) | nonfinite_bit(v.y) | nonfinite_bit(v.z)) & 0x8000_0000) == 0
}
#[inline(always)]
fn m3_nonfinite_bits(m: &M3) -> u32 {
    nonfinite_bit(m[0])
        | nonfinite_bit(m[1])
        | nonfinite_bit(m[2])
        | nonfinite_bit(m[3])
        | nonfinite_bit(m[4])
        | nonfinite_bit(m[5])
        | nonfinite_bit(m[6])
        | nonfinite_bit(m[7])
        | nonfinite_bit(m[8])
}
#[inline(always)]
fn particle_finite<S>(p: &Particle<S>) -> bool {
    let bits = nonfinite_bit(p.x.x)
        | nonfinite_bit(p.x.y)
        | nonfinite_bit(p.x.z)
        | nonfinite_bit(p.v.x)
        | nonfinite_bit(p.v.y)
        | nonfinite_bit(p.v.z)
        | m3_nonfinite_bits(&p.c)
        | m3_nonfinite_bits(&p.f);
    (bits & 0x8000_0000) == 0
}
/// Lowest of the three nodes a particle reaches along each axis, clamped to `0..=n[axis]-3`.
#[inline(always)]
fn base(x: V3, org: V3, inv: f32, n: [usize; 3]) -> [usize; 3] {
    let g = (x - org) * inv;
    let axis = |q: f32, lim: usize| {
        let hi = lim.saturating_sub(3);
        let idx = q - 0.5;
        if !(idx >= 0.0) {
            0
        } else if idx >= hi as f32 {
            hi
        } else {
            (idx as usize).min(hi)
        }
    };
    [axis(g.x, n[0]), axis(g.y, n[1]), axis(g.z, n[2])]
}
struct Scatter<'a, M> {
    dt: f32,
    dx: f32,
    inv: f32,
    org: V3,
    m: &'a M,
    sound: f32,
    n: [usize; 3],
    sy: usize,
    sz: usize,
}
impl<M: Material> Scatter<'_, M> {
    /// Give one particle's mass, momentum and stress to the 27 nodes around it.
    ///
    /// # Safety
    /// Nobody else may touch those nodes meanwhile, and `gv` must hold `cap` nodes.
    #[inline(always)]
    unsafe fn put(&self, p: &Particle<M::State>, gv: Nodes, cap: usize) {
        // SAFETY: passed on.
        unsafe { self.put_in(p, gv, [0; 3], self.sy, self.n[1], self.sz, cap) }
    }
    /// [`Self::put`] into a box of the grid that starts at node `off`, with its own row strides.
    ///
    /// # Safety
    /// As for `put`, and `gv` must hold at least `cap` nodes.
    #[inline(always)]
    unsafe fn put_in(
        &self,
        p: &Particle<M::State>,
        gv: Nodes,
        off: [usize; 3],
        sy: usize,
        bh: usize,
        sz: usize,
        cap: usize,
    ) {
        let bad = nonfinite_bit(p.x.x)
            | nonfinite_bit(p.x.y)
            | nonfinite_bit(p.x.z)
            | nonfinite_bit(p.v.x)
            | nonfinite_bit(p.v.y)
            | nonfinite_bit(p.v.z)
            | m3_nonfinite_bits(&p.c)
            | m3_nonfinite_bits(&p.f)
            | nonfinite_bit(p.kg)
            | nonfinite_bit(p.vol);
        if (bad & 0x8000_0000) != 0 {
            return;
        }
        let g = (p.x - self.org) * self.inv;
        let [bx, by, bz] = base(p.x, self.org, self.inv, self.n);
        let fx = v3(g.x - bx as f32, g.y - by as f32, g.z - bz as f32);
        if !(fx.x >= 0.0
            && fx.x <= 2.5
            && fx.y >= 0.0
            && fx.y <= 2.5
            && fx.z >= 0.0
            && fx.z <= 2.5)
        {
            return;
        }
        if sy < 3 || bh < 3 || sz == 0 {
            return;
        }
        let rx = bx.wrapping_sub(off[0]);
        let ry = by.wrapping_sub(off[1]);
        let rz = bz.wrapping_sub(off[2]);
        if rx >= sy - 2 || ry >= bh - 2 {
            return;
        }
        let Some(last) = rz
            .checked_add(2)
            .and_then(|z| z.checked_mul(sz))
            .and_then(|z| {
                ry.checked_add(2)
                    .and_then(|y| y.checked_mul(sy))
                    .and_then(|y| z.checked_add(y))
            })
            .and_then(|zy| rx.checked_add(2).and_then(|x| zy.checked_add(x)))
        else {
            return;
        };
        if last >= cap {
            return;
        }
        let w = weights(fx);
        let (s, st) = self.m.stress(p, self.sound);
        let k = -self.dt * p.vol * (4.0 * self.inv * self.inv) * s;
        let mut a = [0.0; 9];
        for i in 0..9 {
            a[i] = k * st[i] + p.kg * p.c[i];
        }
        let mv = p.v * p.kg;
        for z in 0..3 {
            for y in 0..3 {
                let wyz = w[y].y * w[z].z;
                let row = (rz + z) * sz + (ry + y) * sy + rx;
                let (dy, dz) = ((y as f32 - fx.y) * self.dx, (z as f32 - fx.z) * self.dx);
                for x in 0..3 {
                    let ww = w[x].x * wyz;
                    let ddx = (x as f32 - fx.x) * self.dx;
                    // SAFETY: `last < cap`, `rx+2 < sy`, `ry+2 < bh`, and the caller owns these nodes.
                    let n = unsafe { &mut *gv.0.add(row + x) };
                    n[0] += ww * (mv.x + a[0] * ddx + a[1] * dy + a[2] * dz);
                    n[1] += ww * (mv.y + a[3] * ddx + a[4] * dy + a[5] * dz);
                    n[2] += ww * (mv.z + a[6] * ddx + a[7] * dy + a[8] * dz);
                    n[3] += ww * p.kg;
                }
            }
        }
    }
}
/// Take velocity and its gradient back from the grid, move, then let the material yield.
#[inline(always)]
fn gather_one<M: Material>(
    p: &mut Particle<M::State>,
    grid: &[[f32; 4]],
    k: &Scatter<M>,
    n: [usize; 3],
    mid: V3,
) {
    if !particle_finite(p) {
        p.f = I3;
        k.m.calm(&mut p.m);
        p.v = v3(0.0, 0.0, 0.0);
        p.c = [0.0; 9];
        p.dens = 1.0;
        p.still = 0.0;
        p.x = k.org + mid;
        return;
    }
    let g = (p.x - k.org) * k.inv;
    let [bx, by, bz] = base(p.x, k.org, k.inv, n);
    let fx = v3(g.x - bx as f32, g.y - by as f32, g.z - bz as f32);
    let w = weights(fx);
    let mut v = v3(0.0, 0.0, 0.0);
    let mut c = [0.0f32; 9];
    let mut md = 0.0;
    for z in 0..3 {
        for y in 0..3 {
            let wyz = w[y].y * w[z].z;
            let row = (bz + z) * k.sz + (by + y) * k.sy + bx;
            let (dy, dz) = (y as f32 - fx.y, z as f32 - fx.z);
            for x in 0..3 {
                let ww = w[x].x * wyz;
                let n = &grid[row + x];
                let ddx = x as f32 - fx.x;
                let (a, b, d) = (ww * n[0], ww * n[1], ww * n[2]);
                v.x += a;
                v.y += b;
                v.z += d;
                md += ww * n[3];
                c[0] += a * ddx;
                c[1] += a * dy;
                c[2] += a * dz;
                c[3] += b * ddx;
                c[4] += b * dy;
                c[5] += b * dz;
                c[6] += d * ddx;
                c[7] += d * dy;
                c[8] += d * dz;
            }
        }
    }
    let ic = 4.0 * k.inv;
    c.iter_mut().for_each(|q| *q *= ic);
    p.v = v;
    p.c = c;
    p.dens = md / (k.dx * k.dx * k.dx) * p.vol / p.kg;
    p.x += v * k.dt;
    let (m, gx, gy, gz) = (
        3.0 * k.dx,
        n[0] as f32 * k.dx,
        n[1] as f32 * k.dx,
        n[2] as f32 * k.dx,
    );
    p.x = v3(
        clamp(p.x.x, k.org.x + m, k.org.x + gx - m),
        clamp(p.x.y, k.org.y + m, k.org.y + gy - m),
        clamp(p.x.z, k.org.z + m, k.org.z + gz - m),
    );
    // trial deformation; the material yields
    let t = [
        1.0 + k.dt * c[0],
        k.dt * c[1],
        k.dt * c[2],
        k.dt * c[3],
        1.0 + k.dt * c[4],
        k.dt * c[5],
        k.dt * c[6],
        k.dt * c[7],
        1.0 + k.dt * c[8],
    ];
    k.m.plastic(p, &t, k.dt);
    if !particle_finite(p) || !p.dens.is_finite() {
        p.f = I3;
        k.m.calm(&mut p.m);
        p.v = v3(0.0, 0.0, 0.0);
        p.c = [0.0; 9];
        p.dens = 1.0;
        p.still = 0.0;
        p.x = k.org + mid;
        return;
    }
    let sp = v.dot(v);
    p.still = if sp < 0.02 { p.still + k.dt } else { 0.0 };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct TestMat;
    impl Material for TestMat {
        type State = ();
        const FRICTION: f32 = 0.5;
        const STIFF: f32 = 1.0;
        fn fresh(&self, _: f32) {}
        fn stress(&self, p: &Particle<()>, sound: f32) -> (f32, M3) {
            let r = polar(&p.f);
            let mut d = [0.0; 9];
            for i in 0..9 {
                d[i] = p.f[i] - r[i];
            }
            (p.kg / p.vol * sound * sound, mm(&d, &mt(&p.f)))
        }
        fn plastic(&self, p: &mut Particle<()>, t: &M3, _dt: f32) {
            p.f = mm(t, &p.f);
        }
    }

    fn seed_bubble(n: [usize; 3], parallel: bool, count: usize) -> Bubble<TestMat> {
        let mut b = Bubble::new(n, count + 8, 1.0, parallel, TestMat);
        let c = v3(0.0, 0.5, 0.0);
        b.wake(c, 0.05);
        for i in 0..count {
            let fx = (i % 10) as f32 * 0.015 - 0.075;
            let fy = ((i / 10) % 10) as f32 * 0.015 - 0.075;
            let fz = (i / 100) as f32 * 0.015;
            let _ = b.add(c + v3(fx, fy, fz), V3::default(), 0.001, 1000.0, 0.0);
        }
        b
    }

    #[test]
    fn nonfinite_components_in_every_field_recover_cleanly() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for parallel in [false, true] {
                let mut b = seed_bubble([16, 16, 16], parallel, 2);
                let mid = b.org + v3(16.0, 16.0, 16.0) * (b.dx * 0.5);
                let healthy = b.p[1];
                let cases: Vec<Box<dyn Fn(&mut Particle<()>)>> = vec![
                    Box::new(move |p| p.x.x = bad),
                    Box::new(move |p| p.x.y = bad),
                    Box::new(move |p| p.x.z = bad),
                    Box::new(move |p| p.v.x = bad),
                    Box::new(move |p| p.v.y = bad),
                    Box::new(move |p| p.v.z = bad),
                ];
                for mutate in cases {
                    b.p[0] = healthy;
                    mutate(&mut b.p[0]);
                    b.step(0.001, &[], |_| 1.0, |_| v3(0.0, 1.0, 0.0), false);
                    assert!(particle_finite(&b.p[0]), "bad={bad} par={parallel}");
                    assert!(particle_finite(&b.p[1]), "neighbor poisoned bad={bad}");
                    assert!((b.p[0].x - mid).len() < 1e-5);
                    assert_eq!(b.p[0].f, I3);
                    assert_eq!(b.p[0].c, [0.0; 9]);
                }
                for idx in 0..9 {
                    b.p[0] = healthy;
                    b.p[0].c[idx] = bad;
                    b.step(0.001, &[], |_| 1.0, |_| v3(0.0, 1.0, 0.0), false);
                    assert!(particle_finite(&b.p[0]), "c[{idx}]={bad}");
                    assert!(particle_finite(&b.p[1]), "neighbor poisoned by c[{idx}]");
                    assert_eq!(b.p[0].f, I3);
                }
                for idx in 1..9 {
                    b.p[0] = healthy;
                    b.p[0].f[idx] = bad;
                    b.step(0.001, &[], |_| 1.0, |_| v3(0.0, 1.0, 0.0), false);
                    assert!(particle_finite(&b.p[0]), "f[{idx}]={bad}");
                    assert!(particle_finite(&b.p[1]), "neighbor poisoned by f[{idx}]");
                    assert_eq!(b.p[0].f, I3);
                }
            }
        }
    }

    #[test]
    fn huge_coords_and_tiny_grids_never_oob() {
        for parallel in [false, true] {
            for count in [4usize, 700usize] {
                let mut b = seed_bubble([24, 24, 24], parallel, count);
                b.p[0].x = v3(1e20, -1e20, 1e30);
                b.p[1].x = v3(-1e30, 1e25, -1e20);
                b.p[2].x = v3(f32::MAX, -f32::MAX, f32::MAX * 0.5);
                b.step(0.001, &[], |_| 1.0, |_| v3(0.0, 1.0, 0.0), false);
                for p in &b.p {
                    assert!(particle_finite(p), "non-finite particle after huge coord");
                }
            }
        }
        for dim in [2, 3] {
            for parallel in [false, true] {
                let mut tiny = Bubble::new([dim, dim, dim], 4, 1.0, parallel, TestMat);
                tiny.wake(v3(0.0, 0.0, 0.0), 0.05);
                tiny.p.push(Particle {
                    x: v3(10.0, 10.0, 10.0),
                    v: V3::default(),
                    c: [0.0; 9],
                    f: I3,
                    kg: 0.001,
                    vol: 1e-6,
                    weak: 1.0,
                    dens: 1.0,
                    still: 0.0,
                    m: (),
                });
                tiny.step(0.001, &[], |_| 1.0, |_| v3(0.0, 1.0, 0.0), false);
            }
        }
        assert_eq!(base(v3(1e20, -1e20, f32::NAN), v3(0.0, 0.0, 0.0), 20.0, [16, 16, 16]), [13, 0, 0]);
        assert_eq!(base(v3(0.0, 0.0, 0.0), v3(0.0, 0.0, 0.0), 20.0, [2, 2, 2]), [0, 0, 0]);
    }

    #[test]
    fn new_frame_resets_active_solid_cache() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let mut b = seed_bubble([24, 24, 24], false, 8);
        let calls = AtomicUsize::new(0);
        b.new_frame();
        b.step(
            0.001,
            &[],
            |_| {
                calls.fetch_add(1, Ordering::Relaxed);
                1.0
            },
            |_| v3(0.0, 1.0, 0.0),
            true,
        );
        let first = calls.load(Ordering::Relaxed);
        assert!(first > 0);
        // Same frame: cached nodes must not be re-queried.
        b.step(
            0.001,
            &[],
            |_| {
                calls.fetch_add(1, Ordering::Relaxed);
                1.0
            },
            |_| v3(0.0, 1.0, 0.0),
            true,
        );
        assert_eq!(calls.load(Ordering::Relaxed), first);
        // After new_frame(): active box was reset to NaN, so solid is queried again.
        b.new_frame();
        b.step(
            0.001,
            &[],
            |_| {
                calls.fetch_add(1, Ordering::Relaxed);
                1.0
            },
            |_| v3(0.0, 1.0, 0.0),
            true,
        );
        assert!(calls.load(Ordering::Relaxed) > first);
        // Frame with has_solid = false leaves dirty box empty and all entries NaN.
        b.new_frame();
        assert!(b.sol.iter().all(|s| s.is_nan()));
        b.step(0.001, &[], |_| 1.0, |_| v3(0.0, 1.0, 0.0), false);
        b.new_frame();
        assert!(b.sol.iter().all(|s| s.is_nan()));
    }
}
