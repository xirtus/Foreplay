//! MLS-MPM sand bubble (Hu et al. 2018) with APIC transfer (Jiang et al. 2015) and the
//! Drucker-Prager sand of Klar et al. 2016 on Hencky strain, with the tip of the cone moved into
//! tension by capillary cohesion. Damp sand holds clods, dry sand pours, drowned sand slumps.
//! A bubble wakes, solves for a few seconds, then hands its mass back to the ground.
//!
//! Real time needs softer sand than the film solver: stiffness is set from a target sound speed so
//! that an explicit step stays stable at 2-4 ms.
use crate::util::*;
pub use foreplay_lattice::mat3::svd;
use foreplay_lattice::mat3::{M3, mm, mt};
pub use foreplay_lattice::mpm::{Capsule, Material};

pub const GX: usize = 48;
pub const GY: usize = 40;
pub const GZ: usize = 48;
pub const MAXP: usize = 9000;

/// Sand on the shared solver.
pub type Bubble = foreplay_lattice::mpm::Bubble<WetSand>;
pub type Particle = foreplay_lattice::mpm::Particle<Wet>;
/// An empty sand bubble.
pub fn bubble() -> Bubble {
    Bubble::new([GX, GY, GZ], MAXP, 1.0, false, WetSand)
}

/// A number that stays with a particle and hardly ever repeats, for the picture.
pub fn seed(p: &Particle) -> u32 {
    p.weak.to_bits() ^ p.vol.to_bits().rotate_left(9)
}

/// What a sand particle carries.
#[derive(Clone, Copy, Debug)]
pub struct Wet {
    pub t: M3,     // Kirchhoff stress over the stiffness, from the last plastic step
    pub vc: f32,   // volume gained while torn open, given back before it can push again
    pub bond: f32, // capillary bridges still whole, 0..1
    pub s: f32,    // saturation
}

/// Drucker-Prager sand on Hencky strain, with the tip of the cone moved into tension by capillary
/// cohesion from the moisture.
#[derive(Clone, Copy, Debug, Default)]
pub struct WetSand;
impl Material for WetSand {
    type State = Wet;
    const FRICTION: f32 = 0.6;
    const STIFF: f32 = 1.45;
    #[inline(always)]
    fn fresh(&self, wet: f32) -> Wet {
        Wet {
            t: [0.0; 9],
            vc: 0.0,
            bond: 1.0,
            s: wet,
        }
    }
    #[inline(always)]
    fn noise(&self, p: V3) -> f32 {
        crate::util::plain::vn3(p)
    }
    /// The stress was found when the particle was last made plastic.
    #[inline(always)]
    fn stress(&self, p: &Particle, sound: f32) -> (f32, M3) {
        (p.kg / p.vol * sound * sound, p.m.t)
    }
    /// Return the stress to the yield cone.
    #[inline(always)]
    fn plastic(&self, p: &mut Particle, t: &M3, dt: f32) {
        let f = mm(t, &p.f);
        let (u, s, vv) = svd(&f);
        let coh = crate::field::cohesion(p.m.s) * (0.35 + 0.65 * p.weak);
        let q = clamp(coh, 0.0, 1.4);
        // 33 degrees, falling to 13 when the pores are full and carry the load
        let alpha = lerp(0.362, 0.130, smooth(0.93, 0.99, p.m.s));
        let tip = 0.085 * q * p.m.bond;
        let mut e = [
            s[0].max(0.05).dln(),
            s[1].max(0.05).dln(),
            s[2].max(0.05).dln(),
        ];
        let tr0 = e[0] + e[1] + e[2];
        let tr = tr0 + p.m.vc;
        const MU: f32 = 0.385; // over E, nu 0.3
        const LA: f32 = 0.577;
        if tr >= tip {
            // torn open: no stress, the bridges snap
            e = [0.0; 3];
            p.m.vc = (p.m.vc + tr0).clamp(0.0, 0.6);
            p.m.bond *= 0.80;
        } else {
            if p.m.vc > 0.0 {
                let give = p.m.vc.min((tr - tr0).max(0.0));
                p.m.vc -= give;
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
                p.m.bond = (p.m.bond + dt * 6.0).min(1.0); // pressed together, it sticks again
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
        p.m.t = mm(&ug, &mt(&u));
    }
    fn calm(&self, s: &mut Wet) {
        s.t = [0.0; 9];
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
        for p in b.p.iter().filter(|p| p.m.s >= LOOSE) {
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
        for p in b.p.iter().filter(|p| p.m.s >= LOOSE) {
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
                        a[4] += w * p.m.s;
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
