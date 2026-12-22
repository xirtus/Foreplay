//! MLS-MPM snow bubble (Hu et al. 2018) with APIC transfer (Jiang et al. 2015) and the snow
//! plasticity of Stomakhin et al. 2013: fixed-corotated elasticity, singular-value clamp,
//! exponential hardening. A bubble wakes, solves for a few seconds, then hands its mass back.
//!
//! Real time needs softer snow than the film solver: E is set from a target sound speed so that
//! an explicit step stays stable at 2-4 ms, while gravity still only strains the pile slightly.
use crate::util::*;

/// Particles are sorted into columns of B x B cells so that columns that do not touch run at once.
const B: usize = 4;
/// Runs of particles that fill their own copy of a clump's grid box (see `Bubble::step`).
const RUNS: usize = 8;
type M3 = [f32; 9]; // row major
const I3: M3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

#[inline(always)]
fn mm(a: &M3, b: &M3) -> M3 {
    let mut r = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
        }
    }
    r
}
#[inline(always)]
fn mt(a: &M3) -> M3 {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}
#[inline(always)]
pub fn det(a: &M3) -> f32 {
    a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6])
        + a[2] * (a[3] * a[7] - a[4] * a[6])
}
/// F = U diag(s) V^T by Jacobi sweeps on F^T F. U is rebuilt so that both are rotations when det F > 0.
pub fn svd(f: &M3) -> (M3, [f32; 3], M3) {
    let mut s = mm(&mt(f), f);
    let mut v = I3;
    for _ in 0..4 {
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = s[p * 3 + q];
            if apq.abs() < 1e-9 {
                continue;
            }
            let tau = (s[q * 3 + q] - s[p * 3 + p]) / (2.0 * apq);
            let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
            let c = 1.0 / (1.0 + t * t).sqrt();
            let sn = t * c;
            for k in 0..3 {
                let (a, b) = (s[k * 3 + p], s[k * 3 + q]);
                s[k * 3 + p] = c * a - sn * b;
                s[k * 3 + q] = sn * a + c * b;
            }
            for k in 0..3 {
                let (a, b) = (s[p * 3 + k], s[q * 3 + k]);
                s[p * 3 + k] = c * a - sn * b;
                s[q * 3 + k] = sn * a + c * b;
            }
            for k in 0..3 {
                let (a, b) = (v[k * 3 + p], v[k * 3 + q]);
                v[k * 3 + p] = c * a - sn * b;
                v[k * 3 + q] = sn * a + c * b;
            }
        }
    }
    let sg = [
        s[0].max(1e-12).sqrt(),
        s[4].max(1e-12).sqrt(),
        s[8].max(1e-12).sqrt(),
    ];
    let fv = mm(f, &v);
    let mut u = [0.0; 9];
    for c in 0..3 {
        let i = 1.0 / sg[c];
        for r in 0..3 {
            u[r * 3 + c] = fv[r * 3 + c] * i;
        }
    }
    (u, sg, v)
}

#[derive(Clone, Copy, Debug)]
pub struct Particle {
    pub x: V3,
    pub v: V3,
    pub c: M3,
    pub f: M3,
    pub jp: f32,
    pub kg: f32,
    pub vol: f32,
    pub weak: f32, // spatially coherent strength, so that lumps part along weak planes
    pub dens: f32, // grid density relative to rest, for rendering
    pub still: f32,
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
pub struct Bubble {
    /// grid nodes along x, y, z
    pub n: [usize; 3],
    pub max: usize,
    /// particle spacing against the browser version's; stiffness in pascals stays the same
    pub flow: f32,
    pub parallel: bool,
    pub dx: f32,
    pub org: V3,
    pub p: Vec<Particle>,
    gv: Vec<[f32; 4]>, // xyz momentum or velocity, w mass
    bx: [usize; 6],
    order: Vec<u32>, // particles sorted by column
    start: Vec<u32>,
    cols: Vec<(f32, V3)>,     // terrain height and normal per grid column
    sol: Vec<f32>, // distance to built snow per node, looked up once per frame (NaN: not yet)
    part: Vec<Vec<[f32; 4]>>, // a clump's share of the grid per run of particles, summed after
    pub theta_c: f32,
    pub theta_s: f32,
    pub xi: f32,
    pub sound: f32,
    pub cfl: f32,
    pub friction: f32,
    pub awake: bool,
    pub age: f32,
    pub substeps: u32,
}
impl Bubble {
    pub fn new(n: [usize; 3], max: usize, flow: f32, parallel: bool) -> Bubble {
        let [gx, gy, gz] = n;
        Bubble {
            n,
            max,
            flow,
            parallel,
            order: vec![],
            start: vec![],
            dx: 0.05,
            org: v3(0.0, 0.0, 0.0),
            p: Vec::with_capacity(max),
            gv: vec![[0.0; 4]; gx * gy * gz],
            bx: [0, gx, 0, gy, 0, gz],
            cols: vec![(0.0, v3(0.0, 1.0, 0.0)); gx * gz],
            sol: vec![],
            part: vec![],
            theta_c: 2.5e-2,
            theta_s: 7.5e-3,
            xi: 10.0,
            sound: 4.75,
            cfl: 0.8,
            friction: 0.55,
            awake: false,
            age: 0.0,
            substeps: 0,
        }
    }
    /// Temperature to Stomakhin's table: larger thetas are chunky and wet, smaller powdery and dry.
    pub fn material(&mut self, t: f32) {
        let coh = crate::field::props(t).cohesion;
        let wet = crate::field::props(t).wet;
        self.theta_c = lerp(1.2e-2, 3.2e-2, coh) + 0.02 * wet;
        self.theta_s = lerp(1.6e-3, 9.0e-3, coh) + 0.004 * wet;
        self.xi = lerp(6.0, 10.0, coh) - 4.0 * wet;
        self.friction = lerp(0.42, 0.75, coh);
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
    pub fn add(&mut self, x: V3, v: V3, kg: f32, rho: f32, jp: f32) -> bool {
        if self.p.len() >= self.max || !self.holds(x) {
            return false;
        }
        let s = 0.9 / (self.dx * 3.2);
        let n = vn3(x * s) * 0.7 + vn3(x * (s * 2.3) + v3(5.0, 1.0, 2.0)) * 0.5;
        self.awake = true;
        self.p.push(Particle {
            x,
            v,
            c: [0.0; 9],
            f: I3,
            jp,
            kg,
            vol: kg / rho,
            weak: clamp(1.0 + 0.85 * n, 0.12, 1.9),
            dens: 1.0,
            still: 0.0,
        });
        true
    }
    /// Forget last frame's distances to built snow.
    pub fn new_frame(&mut self) {
        let [gx, gy, gz] = self.n;
        self.sol.clear();
        self.sol.resize(gx * gy * gz, f32::NAN);
    }
    pub fn dt_max(&self) -> f32 {
        // sound speed grows with hardening, which is capped at e^1 of stiffness; `cfl` is measured
        // by tests::mpm_is_stable_at_the_shipping_step
        (self.cfl * self.dx / (self.sound * 1.75)).min(0.0042)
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
        let mut nb = [gx, 0, gy, 0, gz, 0];
        for p in &self.p {
            let [bx, by, bz] = base(p.x, self.org, inv);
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
            xi: self.xi,
            sound: self.sound,
            sy: gx,
            sz: gx * gy,
        };
        let gv = Nodes(self.gv.as_mut_ptr());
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
                    // SAFETY: this run's own copy, sized to the box that holds every particle's 27 nodes.
                    unsafe { sim.put_in(p, q, off, bw, bw * bh) }
                }
            });
            let part = &self.part[..RUNS];
            let layers: Vec<usize> = (0..bd).collect();
            let gv = &gv;
            each(true, &layers, |&z| {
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
            let col = |p: &Particle| {
                let [bx, _, bz] = base(p.x, sim.org, inv);
                bz / B * cx + bx / B
            };
            self.start.clear();
            self.start.resize(cx * cz + 1, 0);
            for p in &self.p {
                self.start[col(p) + 1] += 1;
            }
            for i in 0..cx * cz {
                self.start[i + 1] += self.start[i];
            }
            let mut at = self.start.clone();
            self.order.resize(self.p.len(), 0);
            for (i, p) in self.p.iter().enumerate() {
                let c = col(p);
                self.order[at[c] as usize] = i as u32;
                at[c] += 1;
            }
            let (p, order, start) = (&self.p, &self.order, &self.start);
            for colour in 0..4 {
                let list: Vec<usize> = (0..cx * cz)
                    .filter(|c| {
                        ((c / cx) & 1) * 2 + ((c % cx) & 1) == colour && start[*c] < start[*c + 1]
                    })
                    .collect();
                each(p.len() > 600, &list, |&c| {
                    for &i in &order[start[c] as usize..start[c + 1] as usize] {
                        // SAFETY: columns running together are B >= 3 cells apart, so their nodes differ.
                        unsafe { sim.put(&p[i as usize], gv) }
                    }
                });
            }
        } else {
            for p in &self.p {
                // SAFETY: one particle at a time.
                unsafe { sim.put(p, gv) }
            }
        }
        // grid: gravity and colliders
        self.bx = if nb[1] == 0 { [0; 6] } else { nb };
        let nb = self.bx;
        let mu = self.friction;
        let (org, cols) = (self.org, &self.cols);
        let sol = Dist(self.sol.as_mut_ptr());
        let par = self.parallel && self.p.len() > 600;
        let layers: Vec<usize> = (nb[4]..nb[5]).collect();
        each(par, &layers, |&k| {
            let (gv, sol) = (gv, sol);
            for j in nb[2]..nb[3] {
                for i in nb[0]..nb[1] {
                    let id = (k * gy + j) * gx + i;
                    // SAFETY: each layer of the grid belongs to one worker.
                    let node = unsafe { &mut *gv.0.add(id) };
                    let m = node[3];
                    if m <= 1e-9 {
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
                        // SAFETY: as for the node; `new_frame` sized this list to the grid.
                        let s = unsafe { &mut *sol.0.add(id) };
                        if s.is_nan() {
                            *s = solid(x);
                        }
                        if *s < dx * 0.2 {
                            v = slide(v, v3(0.0, 0.0, 0.0), grad(x), mu, 0.0);
                        }
                    }
                    let lim = dx / dt * 0.45;
                    if i < 3 || i > gx - 4 {
                        v.x = 0.0;
                    }
                    if j < 3 {
                        v.y = v.y.max(0.0);
                    }
                    if j > gy - 4 {
                        v.y = v.y.min(0.0);
                    }
                    if k < 3 || k > gz - 4 {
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
        });
        // grid to particles
        let (tc, ts) = (self.theta_c, self.theta_s);
        let grid = &self.gv;
        let mid = v3(gx as f32 * dx, gy as f32 * dx, gz as f32 * dx) * 0.5;
        slices(par, &mut self.p, 256, |_, ps| {
            for p in ps {
                gather_one(p, grid, &sim, [gx, gy, gz], mid, (tc, ts));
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

/// Lowest of the three nodes a particle reaches along each axis.
#[inline(always)]
fn base(x: V3, org: V3, inv: f32) -> [usize; 3] {
    let g = (x - org) * inv;
    [
        (g.x - 0.5) as usize,
        (g.y - 0.5) as usize,
        (g.z - 0.5) as usize,
    ]
}
#[derive(Clone, Copy)]
struct Scatter {
    dt: f32,
    dx: f32,
    inv: f32,
    org: V3,
    xi: f32,
    sound: f32,
    sy: usize,
    sz: usize,
}
impl Scatter {
    /// Give one particle's mass, momentum and stress to the 27 nodes around it.
    ///
    /// # Safety
    /// Nobody else may touch those nodes meanwhile.
    #[inline(always)]
    unsafe fn put(&self, p: &Particle, gv: Nodes) {
        // SAFETY: passed on.
        unsafe { self.put_in(p, gv, [0; 3], self.sy, self.sz) }
    }
    /// [`Self::put`] into a box of the grid that starts at node `off`, with its own row strides.
    ///
    /// # Safety
    /// As for `put`, and the box must hold all 27 nodes.
    #[inline(always)]
    unsafe fn put_in(&self, p: &Particle, gv: Nodes, off: [usize; 3], sy: usize, sz: usize) {
        // SAFETY: the caller's promise; particles are kept three cells inside the grid.
        unsafe {
            let g = (p.x - self.org) * self.inv;
            let [bx, by, bz] = base(p.x, self.org, self.inv);
            let fx = v3(g.x - bx as f32, g.y - by as f32, g.z - bz as f32);
            let w = weights(fx);
            // stress
            let rho = p.kg / p.vol;
            let hard = (self.xi * (1.0 - p.jp)).min(1.0).dexp() * (0.55 + 0.45 * p.weak);
            let e = rho * self.sound * self.sound * hard;
            let nu = 0.2;
            let (mu, la) = (
                e / (2.0 * (1.0 + nu)),
                e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
            );
            // F is stored as R S after the plastic step, so the rotation is cheap: one polar step
            let j = det(&p.f);
            let r = polar(&p.f);
            let mut st = [0.0; 9];
            let df = [
                p.f[0] - r[0],
                p.f[1] - r[1],
                p.f[2] - r[2],
                p.f[3] - r[3],
                p.f[4] - r[4],
                p.f[5] - r[5],
                p.f[6] - r[6],
                p.f[7] - r[7],
                p.f[8] - r[8],
            ];
            let pf = mm(&df, &mt(&p.f));
            for i in 0..9 {
                st[i] = 2.0 * mu * pf[i];
            }
            let pj = la * (j - 1.0) * j;
            st[0] += pj;
            st[4] += pj;
            st[8] += pj;
            let k = -self.dt * p.vol * (4.0 * self.inv * self.inv);
            let mut a = [0.0; 9];
            for i in 0..9 {
                a[i] = k * st[i] + p.kg * p.c[i];
            }
            let mv = p.v * p.kg;
            for z in 0..3 {
                for y in 0..3 {
                    let wyz = w[y].y * w[z].z;
                    let row = (bz - off[2] + z) * sz + (by - off[1] + y) * sy + bx - off[0];
                    let (dy, dz) = ((y as f32 - fx.y) * self.dx, (z as f32 - fx.z) * self.dx);
                    for x in 0..3 {
                        let ww = w[x].x * wyz;
                        let ddx = (x as f32 - fx.x) * self.dx;
                        let n = &mut *gv.0.add(row + x);
                        n[0] += ww * (mv.x + a[0] * ddx + a[1] * dy + a[2] * dz);
                        n[1] += ww * (mv.y + a[3] * ddx + a[4] * dy + a[5] * dz);
                        n[2] += ww * (mv.z + a[6] * ddx + a[7] * dy + a[8] * dz);
                        n[3] += ww * p.kg;
                    }
                }
            }
        }
    }
}
/// Take velocity and its gradient back from the grid, move, then let the snow yield.
#[inline(always)]
fn gather_one(
    p: &mut Particle,
    grid: &[[f32; 4]],
    k: &Scatter,
    n: [usize; 3],
    mid: V3,
    (tc, ts): (f32, f32),
) {
    let g = (p.x - k.org) * k.inv;
    let [bx, by, bz] = base(p.x, k.org, k.inv);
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
    // trial deformation, then clamp the singular values: this is where snow breaks or packs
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
    let f = mm(&t, &p.f);
    let (u, s, vv) = svd(&f);
    let (lo, hi) = (1.0 - tc * (0.6 + 0.4 * p.weak), 1.0 + ts * p.weak);
    let n = [
        clamp(s[0], lo, hi),
        clamp(s[1], lo, hi),
        clamp(s[2], lo, hi),
    ];
    let ratio = (s[0] * s[1] * s[2]) / (n[0] * n[1] * n[2]);
    p.jp = clamp(p.jp * ratio, 0.6, 1.6);
    // snow that has come apart holds no tension at all
    if p.jp > 1.12 {
        p.f = I3;
    } else {
        let us = [
            u[0] * n[0],
            u[1] * n[1],
            u[2] * n[2],
            u[3] * n[0],
            u[4] * n[1],
            u[5] * n[2],
            u[6] * n[0],
            u[7] * n[1],
            u[8] * n[2],
        ];
        p.f = mm(&us, &mt(&vv));
    }
    if !(p.x.x.is_finite() && p.f[0].is_finite() && p.v.y.is_finite()) {
        p.f = I3;
        p.v = v3(0.0, 0.0, 0.0);
        p.c = [0.0; 9];
        p.x = k.org + mid;
    }
    let sp = v.dot(v);
    p.still = if sp < 0.02 { p.still + k.dt } else { 0.0 };
}
#[inline(always)]
fn weights(f: V3) -> [V3; 3] {
    let a = |t: f32| 0.5 * (1.5 - t) * (1.5 - t);
    let b = |t: f32| 0.75 - (t - 1.0) * (t - 1.0);
    let c = |t: f32| 0.5 * (t - 0.5) * (t - 0.5);
    [
        v3(a(f.x), a(f.y), a(f.z)),
        v3(b(f.x), b(f.y), b(f.z)),
        v3(c(f.x), c(f.y), c(f.z)),
    ]
}
/// Rotation of a matrix that is already near one (strain is a few percent): two Newton steps.
#[inline(always)]
fn polar(f: &M3) -> M3 {
    let mut r = *f;
    for _ in 0..2 {
        let rr = mm(&r, &mm(&mt(&r), &r));
        for i in 0..9 {
            r[i] = 1.5 * r[i] - 0.5 * rr[i];
        }
    }
    r
}
/// Contact: remove inward normal velocity, Coulomb friction on the rest, optional adhesion.
#[inline(always)]
fn slide(v: V3, vc: V3, n: V3, mu: f32, stick: f32) -> V3 {
    let r = v - vc;
    let vn = r.dot(n);
    if vn > stick {
        return v;
    }
    let t = r - n * vn;
    let l = t.len();
    let j = (-vn).max(0.0) * mu + stick;
    if l <= j + 1e-6 {
        vc
    } else {
        vc + t * (1.0 - j / l)
    }
}
