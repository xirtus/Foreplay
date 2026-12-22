//! MLS-MPM sand bubble (Hu et al. 2018) with APIC transfer (Jiang et al. 2015) and the
//! Drucker-Prager sand of Klar et al. 2016 on Hencky strain, with the tip of the cone moved into
//! tension by capillary cohesion. Damp sand holds clods, dry sand pours, drowned sand slumps.
//! A bubble wakes, solves for a few seconds, then hands its mass back to the ground.
//!
//! Real time needs softer sand than the film solver: stiffness is set from a target sound speed so
//! that an explicit step stays stable at 2-4 ms.
use crate::util::*;

pub const GX: usize = 48;
pub const GY: usize = 40;
pub const GZ: usize = 48;
pub const MAXP: usize = 9000;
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

#[derive(Debug, Clone, Copy)]
pub struct Particle {
    pub x: V3,
    pub v: V3,
    pub c: M3,
    pub f: M3,
    pub t: M3,     // Kirchhoff stress over the stiffness, from the last plastic step
    pub vc: f32,   // volume gained while torn open, given back before it can push again
    pub bond: f32, // capillary bridges still whole, 0..1
    pub s: f32,    // saturation
    pub kg: f32,
    pub vol: f32,
    pub weak: f32, // spatially coherent strength, so that lumps part along weak planes
    pub dens: f32, // grid density relative to rest, for rendering
    pub still: f32,
}
/// Moving collider: capsule a-b with radius r and velocity v; `inv` keeps sand inside (a cupped hand).
#[derive(Debug, Clone, Copy, Default)]
pub struct Capsule {
    pub a: V3,
    pub b: V3,
    pub r: f32,
    pub v: V3,
    pub stick: f32,
}

#[derive(Debug)]
pub struct Bubble {
    pub dx: f32,
    pub org: V3,
    pub p: Vec<Particle>,
    gv: Vec<[f32; 4]>, // xyz momentum or velocity, w mass
    bx: [usize; 6],
    cols: Vec<(f32, V3)>, // terrain height and normal per grid column
    pub sound: f32,
    pub cfl: f32,
    pub friction: f32,
    pub awake: bool,
    pub age: f32,
    pub substeps: u32,
}
impl Default for Bubble {
    fn default() -> Self {
        Self::new()
    }
}

impl Bubble {
    pub fn new() -> Bubble {
        Bubble {
            dx: 0.05,
            org: v3(0.0, 0.0, 0.0),
            p: Vec::with_capacity(MAXP),
            gv: vec![[0.0; 4]; GX * GY * GZ],
            bx: [0, GX, 0, GY, 0, GZ],
            cols: vec![(0.0, v3(0.0, 1.0, 0.0)); GX * GZ],
            sound: 4.75,
            cfl: 0.8,
            friction: 0.6,
            awake: false,
            age: 0.0,
            substeps: 0,
        }
    }
    pub fn wake(&mut self, c: V3, dx: f32) {
        self.dx = dx;
        self.org = v3(
            c.x - GX as f32 * dx * 0.5,
            c.y - GY as f32 * dx * 0.38,
            c.z - GZ as f32 * dx * 0.5,
        );
        self.sound = 95.0 * dx; // softer at glove scale, so the step stays the same
        self.awake = true;
        self.age = 0.0;
    }
    pub fn holds(&self, p: V3) -> bool {
        let g = (p - self.org) * (1.0 / self.dx);
        let m = 4.0;
        g.x > m
            && g.y > m
            && g.z > m
            && g.x < GX as f32 - m
            && g.y < GY as f32 - m
            && g.z < GZ as f32 - m
    }
    pub fn add(&mut self, x: V3, v: V3, kg: f32, rho: f32, wet: f32) -> bool {
        if self.p.len() >= MAXP || !self.holds(x) {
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
            t: [0.0; 9],
            vc: 0.0,
            bond: 1.0,
            s: wet,
            kg,
            vol: kg / rho,
            weak: clamp(1.0 + 0.85 * n, 0.12, 1.9),
            dens: 1.0,
            still: 0.0,
        });
        true
    }
    pub fn dt_max(&self) -> f32 {
        // `cfl` is measured by tests::mpm_is_stable_at_the_shipping_step
        (self.cfl * self.dx / (self.sound * 1.45)).min(0.0042)
    }
    /// Refresh terrain columns once per frame.
    pub fn sample_ground<F: Fn(f32, f32) -> (f32, V3)>(&mut self, f: F) {
        for k in 0..GZ {
            for i in 0..GX {
                self.cols[k * GX + i] = f(
                    self.org.x + i as f32 * self.dx,
                    self.org.z + k as f32 * self.dx,
                );
            }
        }
    }
    pub fn step<S: Fn(V3) -> f32, G: Fn(V3) -> V3>(
        &mut self,
        dt: f32,
        caps: &[Capsule],
        solid: S,
        grad: G,
        has_solid: bool,
    ) {
        let (dx, inv) = (self.dx, 1.0 / self.dx);
        // clear and visit only the box that holds particles
        let b0 = self.bx;
        for k in b0[4]..b0[5] {
            for j in b0[2]..b0[3] {
                self.gv[(k * GY + j) * GX + b0[0]..(k * GY + j) * GX + b0[1]].fill([0.0; 4]);
            }
        }
        let mut nb = [GX, 0, GY, 0, GZ, 0];
        let d4 = 4.0 * inv * inv;
        let (sy, sz) = (GX, GX * GY);
        // particles to grid
        for p in self.p.iter_mut() {
            let g = (p.x - self.org) * inv;
            let (bx, by, bz) = (
                (g.x - 0.5) as usize,
                (g.y - 0.5) as usize,
                (g.z - 0.5) as usize,
            );
            let fx = v3(g.x - bx as f32, g.y - by as f32, g.z - bz as f32);
            nb = [
                nb[0].min(bx),
                nb[1].max(bx + 3),
                nb[2].min(by),
                nb[3].max(by + 3),
                nb[4].min(bz),
                nb[5].max(bz + 3),
            ];
            let w = weights(fx);
            // the stress was found when the particle was last made plastic
            let e = p.kg / p.vol * self.sound * self.sound;
            let k = -dt * p.vol * d4;
            let mut a = [0.0; 9];
            for i in 0..9 {
                a[i] = k * e * p.t[i] + p.kg * p.c[i];
            }
            let mv = p.v * p.kg;
            for z in 0..3 {
                for y in 0..3 {
                    let wyz = w[y].y * w[z].z;
                    let row = (bz + z) * sz + (by + y) * sy + bx;
                    let (dy, dz) = ((y as f32 - fx.y) * dx, (z as f32 - fx.z) * dx);
                    for x in 0..3 {
                        let ww = w[x].x * wyz;
                        let ddx = (x as f32 - fx.x) * dx;
                        let n = &mut self.gv[row + x];
                        n[0] += ww * (mv.x + a[0] * ddx + a[1] * dy + a[2] * dz);
                        n[1] += ww * (mv.y + a[3] * ddx + a[4] * dy + a[5] * dz);
                        n[2] += ww * (mv.z + a[6] * ddx + a[7] * dy + a[8] * dz);
                        n[3] += ww * p.kg;
                    }
                }
            }
        }
        // grid: gravity and colliders
        self.bx = if nb[1] == 0 { [0; 6] } else { nb };
        let nb = self.bx;
        let mu = self.friction;
        for k in nb[4]..nb[5] {
            for j in nb[2]..nb[3] {
                for i in nb[0]..nb[1] {
                    let id = k * sz + j * sy + i;
                    let m = self.gv[id][3];
                    if m <= 1e-9 {
                        continue;
                    }
                    let im = 1.0 / m;
                    let mut v = v3(
                        self.gv[id][0] * im,
                        self.gv[id][1] * im - 9.81 * dt,
                        self.gv[id][2] * im,
                    );
                    let x = self.org + v3(i as f32, j as f32, k as f32) * dx;
                    let (gh, gn) = self.cols[k * GX + i];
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
                    if has_solid && solid(x) < dx * 0.2 {
                        v = slide(v, v3(0.0, 0.0, 0.0), grad(x), mu, 0.0);
                    }
                    let lim = dx / dt * 0.45;
                    if !(3..=GX - 4).contains(&i) {
                        v.x = 0.0;
                    }
                    if j < 3 {
                        v.y = v.y.max(0.0);
                    }
                    if j > GY - 4 {
                        v.y = v.y.min(0.0);
                    }
                    if !(3..=GZ - 4).contains(&k) {
                        v.z = 0.0;
                    }
                    self.gv[id] = [
                        clamp(v.x, -lim, lim),
                        clamp(v.y, -lim, lim),
                        clamp(v.z, -lim, lim),
                        m,
                    ];
                }
            }
        }
        // grid to particles
        let cell = dx * dx * dx;
        for p in self.p.iter_mut() {
            let g = (p.x - self.org) * inv;
            let (bx, by, bz) = (
                (g.x - 0.5) as usize,
                (g.y - 0.5) as usize,
                (g.z - 0.5) as usize,
            );
            let fx = v3(g.x - bx as f32, g.y - by as f32, g.z - bz as f32);
            let w = weights(fx);
            let mut v = v3(0.0, 0.0, 0.0);
            let mut c = [0.0f32; 9];
            let mut md = 0.0;
            for z in 0..3 {
                for y in 0..3 {
                    let wyz = w[y].y * w[z].z;
                    let row = (bz + z) * sz + (by + y) * sy + bx;
                    let (dy, dz) = (y as f32 - fx.y, z as f32 - fx.z);
                    for x in 0..3 {
                        let ww = w[x].x * wyz;
                        let n = &self.gv[row + x];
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
            let ic = 4.0 * inv;
            c.iter_mut().for_each(|q| *q *= ic);
            p.v = v;
            p.c = c;
            p.dens = md / cell * p.vol / p.kg;
            p.x += v * dt;
            let (m, gx, gy, gz) = (3.0 * dx, GX as f32 * dx, GY as f32 * dx, GZ as f32 * dx);
            p.x = v3(
                clamp(p.x.x, self.org.x + m, self.org.x + gx - m),
                clamp(p.x.y, self.org.y + m, self.org.y + gy - m),
                clamp(p.x.z, self.org.z + m, self.org.z + gz - m),
            );
            // trial deformation, then return the stress to the yield cone
            let t = [
                1.0 + dt * c[0],
                dt * c[1],
                dt * c[2],
                dt * c[3],
                1.0 + dt * c[4],
                dt * c[5],
                dt * c[6],
                dt * c[7],
                1.0 + dt * c[8],
            ];
            let f = mm(&t, &p.f);
            let (u, s, vv) = svd(&f);
            let coh = crate::field::cohesion(p.s) * (0.35 + 0.65 * p.weak);
            let q = clamp(coh, 0.0, 1.4);
            // 33 degrees, falling to 13 when the pores are full and carry the load
            let alpha = lerp(0.362, 0.130, smooth(0.93, 0.99, p.s));
            let tip = 0.085 * q * p.bond;
            let mut e = [
                s[0].max(0.05).dln(),
                s[1].max(0.05).dln(),
                s[2].max(0.05).dln(),
            ];
            let tr0 = e[0] + e[1] + e[2];
            let tr = tr0 + p.vc;
            const MU: f32 = 0.385; // over E, nu 0.3
            const LA: f32 = 0.577;
            if tr >= tip {
                // torn open: no stress, the bridges snap
                e = [0.0; 3];
                p.vc = (p.vc + tr0).clamp(0.0, 0.6);
                p.bond *= 0.80;
            } else {
                if p.vc > 0.0 {
                    let give = p.vc.min((tr - tr0).max(0.0));
                    p.vc -= give;
                    for x in e.iter_mut() {
                        *x += give / 3.0;
                    }
                }
                let tr = e[0] + e[1] + e[2];
                let d = [e[0] - tr / 3.0, e[1] - tr / 3.0, e[2] - tr / 3.0];
                let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let over = l + (3.0 * LA + 2.0 * MU) / (2.0 * MU) * (tr - tip) * alpha;
                if over > 0.0 && l > 1e-9 {
                    let k = (1.0 - over / l).max(0.0);
                    e = [
                        d[0] * k + tr / 3.0,
                        d[1] * k + tr / 3.0,
                        d[2] * k + tr / 3.0,
                    ];
                }
                if tr < -0.004 {
                    p.bond = (p.bond + dt * 6.0).min(1.0); // pressed together, it sticks again
                }
            }
            let tr = e[0] + e[1] + e[2];
            let n = [e[0].dexp(), e[1].dexp(), e[2].dexp()];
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
            let g = [
                2.0 * MU * e[0] + LA * tr,
                2.0 * MU * e[1] + LA * tr,
                2.0 * MU * e[2] + LA * tr,
            ];
            let ug = [
                u[0] * g[0],
                u[1] * g[1],
                u[2] * g[2],
                u[3] * g[0],
                u[4] * g[1],
                u[5] * g[2],
                u[6] * g[0],
                u[7] * g[1],
                u[8] * g[2],
            ];
            p.t = mm(&ug, &mt(&u));
            if !(p.x.x.is_finite() && p.f[0].is_finite() && p.v.y.is_finite()) {
                p.f = I3;
                p.t = [0.0; 9];
                p.v = v3(0.0, 0.0, 0.0);
                p.c = [0.0; 9];
                p.x = self.org + v3(gx, gy, gz) * 0.5;
            }
            let sp = v.dot(v);
            p.still = if sp < 0.02 { p.still + dt } else { 0.0 };
        }
        self.age += dt;
    }
    pub fn energy(&self) -> f32 {
        self.p.iter().map(|p| 0.5 * p.kg * p.v.dot(p.v)).sum()
    }
    pub fn mass(&self) -> f32 {
        self.p.iter().map(|p| p.kg).sum()
    }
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

/// One smooth skin over all the damp and wet particles (Zhu & Bridson 2005), so that a scoop moves
/// as a mass that stretches and parts, and not as a cloud of dots.
#[derive(Debug, Default)]
pub struct Skin {
    acc: Vec<[f32; 5]>, // weight, weighted offset from the node, weighted moisture
    phi: Vec<f32>,
    pub mesh: crate::volume::Mesh,
}
pub const LOOSE: f32 = 0.10; // drier than this, grains are drawn one by one
impl Skin {
    pub fn build(&mut self, b: &Bubble, scratch: &mut Vec<u32>) -> usize {
        self.mesh.v.clear();
        self.mesh.i.clear();
        let mut lo = v3(1e9, 1e9, 1e9);
        let mut hi = v3(-1e9, -1e9, -1e9);
        let mut n = 0;
        for p in b.p.iter().filter(|p| p.s >= LOOSE) {
            lo = v3(lo.x.min(p.x.x), lo.y.min(p.x.y), lo.z.min(p.x.z));
            hi = v3(hi.x.max(p.x.x), hi.y.max(p.x.y), hi.z.max(p.x.z));
            n += 1;
        }
        if n == 0 {
            return 0;
        }
        let size = hi - lo;
        // the finest grid that fits a fixed budget of nodes
        let mut h = b.dx * 0.26;
        let pad = 4.0;
        let dim = |h: f32| {
            [
                (size.x / h + pad * 2.0) as usize + 2,
                (size.y / h + pad * 2.0) as usize + 2,
                (size.z / h + pad * 2.0) as usize + 2,
            ]
        };
        while dim(h).iter().product::<usize>() > 150_000 {
            h *= 1.12;
        }
        let d = dim(h);
        let org = lo - v3(pad, pad, pad) * h;
        self.acc.clear();
        self.acc.resize(d[0] * d[1] * d[2], [0.0; 5]);
        let sp = b.dx * 0.5;
        let r = (sp * 1.55).max(h * 1.6);
        let ir2 = 1.0 / (r * r);
        let m = (r / h).ceil() as i32;
        for p in b.p.iter().filter(|p| p.s >= LOOSE) {
            let g = (p.x - org) * (1.0 / h);
            let (ci, cj, ck) = (g.x.round() as i32, g.y.round() as i32, g.z.round() as i32);
            for k in ck - m..=ck + m {
                for j in cj - m..=cj + m {
                    let (dy, dz) = (g.y - j as f32, g.z - k as f32);
                    for i in ci - m..=ci + m {
                        let dx = g.x - i as f32;
                        let q = 1.0 - (dx * dx + dy * dy + dz * dz) * h * h * ir2;
                        if q <= 0.0 {
                            continue;
                        }
                        let w = q * q * q;
                        let a = &mut self.acc[(k as usize * d[1] + j as usize) * d[0] + i as usize];
                        a[0] += w;
                        a[1] += w * dx;
                        a[2] += w * dy;
                        a[3] += w * dz;
                        a[4] += w * p.s;
                    }
                }
            }
        }
        self.phi.clear();
        self.phi.extend(self.acc.iter().map(|a| {
            if a[0] < 1e-5 {
                return r;
            }
            let i = h / a[0];
            let l = (a[1] * a[1] + a[2] * a[2] + a[3] * a[3]).sqrt() * i;
            l - sp * lerp(0.40, 0.66, smooth(0.3, 2.2, a[0]))
        }));
        crate::volume::surface_nets(
            &self.phi,
            d,
            h,
            org,
            [1; 3],
            [d[0] - 2, d[1] - 2, d[2] - 2],
            scratch,
            &mut self.mesh,
        );
        for v in self.mesh.v.chunks_mut(8) {
            let g = (v3(v[0], v[1], v[2]) - org) * (1.0 / h);
            let a = &self.acc[(g.z.round() as usize * d[1] + g.y.round() as usize) * d[0]
                + g.x.round() as usize];
            v[7] = if a[0] > 1e-5 { a[4] / a[0] } else { 0.5 };
        }
        self.mesh.i.len()
    }
}
