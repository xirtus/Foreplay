//! MLS-MPM snow bubble (Hu et al. 2018) with APIC transfer (Jiang et al. 2015) and the snow
//! plasticity of Stomakhin et al. 2013: fixed-corotated elasticity, singular-value clamp,
//! exponential hardening. A bubble wakes, solves for a few seconds, then hands its mass back.
//!
//! Real time needs softer snow than the film solver: E is set from a target sound speed so that
//! an explicit step stays stable at 2-4 ms, while gravity still only strains the pile slightly.
use crate::util::*;
use foreplay_lattice::mat3::{I3, mm};
pub use foreplay_lattice::mat3::{M3, det, svd};
pub use foreplay_lattice::mpm::{Capsule, Material};

/// Symmetric `A^T * A` (upper triangle `[00, 01, 02, 11, 12, 22]`).
#[inline(always)]
fn gram_sym(a: &M3) -> [f32; 6] {
    [
        a[0] * a[0] + a[3] * a[3] + a[6] * a[6],
        a[0] * a[1] + a[3] * a[4] + a[6] * a[7],
        a[0] * a[2] + a[3] * a[5] + a[6] * a[8],
        a[1] * a[1] + a[4] * a[4] + a[7] * a[7],
        a[1] * a[2] + a[4] * a[5] + a[7] * a[8],
        a[2] * a[2] + a[5] * a[5] + a[8] * a[8],
    ]
}

/// Two-step Newton polar decomposition exploiting `R^T R` symmetry.
#[inline(always)]
fn polar_fast(f: &M3) -> M3 {
    let mut r = *f;
    for _ in 0..2 {
        let g = gram_sym(&r);
        let mut rr = [0.0f32; 9];
        for row in 0..3 {
            let (a, b, c) = (r[row * 3], r[row * 3 + 1], r[row * 3 + 2]);
            rr[row * 3] = a * g[0] + b * g[1] + c * g[2];
            rr[row * 3 + 1] = a * g[1] + b * g[3] + c * g[4];
            rr[row * 3 + 2] = a * g[2] + b * g[4] + c * g[5];
        }
        for i in 0..9 {
            r[i] = 1.5 * r[i] - 0.5 * rr[i];
        }
    }
    r
}

/// Fast Jacobi SVD exploiting symmetry of `F^T F` with early convergence exit.
#[inline(always)]
fn svd_fast(f: &M3) -> (M3, [f32; 3], M3) {
    let g = gram_sym(f);
    let mut s = [
        g[0], g[1], g[2],
        g[1], g[3], g[4],
        g[2], g[4], g[5],
    ];
    let mut v = I3;
    for _ in 0..4 {
        let max_off = s[1].abs().max(s[2].abs()).max(s[5].abs());
        if max_off < 1e-7 {
            break;
        }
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
    let (i0, i1, i2) = (1.0 / sg[0], 1.0 / sg[1], 1.0 / sg[2]);
    let u = [
        fv[0] * i0, fv[1] * i1, fv[2] * i2,
        fv[3] * i0, fv[4] * i1, fv[5] * i2,
        fv[6] * i0, fv[7] * i1, fv[8] * i2,
    ];
    (u, sg, v)
}

/// Snow on the shared solver.
pub type Bubble = foreplay_lattice::mpm::Bubble<SnowPack>;
/// A snow particle; its material state is `jp`, the volume it has been packed (< 1) or torn (> 1) by.
pub type Particle = foreplay_lattice::mpm::Particle<f32>;

/// Snow after Stomakhin et al. 2013: fixed-corotated elasticity, singular-value clamp,
/// exponential hardening.
#[derive(Clone, Copy, Debug)]
pub struct SnowPack {
    /// critical compression and stretch: past these the snow yields
    pub theta_c: f32,
    pub theta_s: f32,
    /// hardening
    pub xi: f32,
}
impl Default for SnowPack {
    fn default() -> Self {
        SnowPack {
            theta_c: 2.5e-2,
            theta_s: 7.5e-3,
            xi: 10.0,
        }
    }
}
impl Material for SnowPack {
    type State = f32;
    const FRICTION: f32 = 0.55;
    // sound speed grows with hardening, which is capped at e^1 of stiffness
    const STIFF: f32 = 1.75;
    #[inline(always)]
    fn fresh(&self, jp: f32) -> f32 {
        jp
    }
    #[inline(always)]
    fn stress(&self, p: &Particle, sound: f32) -> (f32, M3) {
        if !(p.vol.is_finite()
            && p.vol > 0.0
            && p.kg.is_finite()
            && sound.is_finite()
            && p.m.is_finite()
            && p.weak.is_finite())
            || p.f == I3
        {
            return (1.0, [0.0; 9]);
        }
        let rho = p.kg / p.vol;
        let x = self.xi * (1.0 - p.m);
        let exp_h = if x >= 1.0 {
            std::f32::consts::E
        } else {
            x.dexp()
        };
        let hard = exp_h * (0.55 + 0.45 * p.weak);
        let e = rho * sound * sound * hard;
        const TWO_MU_PER_E: f32 = 1.0 / 1.2;
        const LA_PER_E: f32 = 0.2 / (1.2 * 0.6);
        let (two_mu, la) = (e * TWO_MU_PER_E, e * LA_PER_E);
        // F is stored as R S after the plastic step, so the rotation is cheap: one polar step
        let j = det(&p.f);
        if !j.is_finite() || !e.is_finite() {
            return (1.0, [0.0; 9]);
        }
        let r = polar_fast(&p.f);
        let f = &p.f;
        let (df0, df1, df2) = (f[0] - r[0], f[1] - r[1], f[2] - r[2]);
        let (df3, df4, df5) = (f[3] - r[3], f[4] - r[4], f[5] - r[5]);
        let (df6, df7, df8) = (f[6] - r[6], f[7] - r[7], f[8] - r[8]);
        let pj = la * (j - 1.0) * j;
        let st = [
            two_mu * (df0 * f[0] + df1 * f[1] + df2 * f[2]) + pj,
            two_mu * (df0 * f[3] + df1 * f[4] + df2 * f[5]),
            two_mu * (df0 * f[6] + df1 * f[7] + df2 * f[8]),
            two_mu * (df3 * f[0] + df4 * f[1] + df5 * f[2]),
            two_mu * (df3 * f[3] + df4 * f[4] + df5 * f[5]) + pj,
            two_mu * (df3 * f[6] + df4 * f[7] + df5 * f[8]),
            two_mu * (df6 * f[0] + df7 * f[1] + df8 * f[2]),
            two_mu * (df6 * f[3] + df7 * f[4] + df8 * f[5]),
            two_mu * (df6 * f[6] + df7 * f[7] + df8 * f[8]) + pj,
        ];
        (1.0, st)
    }
    /// Clamp the singular values: this is where snow breaks or packs.
    #[inline(always)]
    fn plastic(&self, p: &mut Particle, t: &M3, _dt: f32) {
        let f = mm(t, &p.f);
        if f.iter().any(|x| !x.is_finite()) {
            p.f = I3;
            if !p.m.is_finite() {
                p.m = 1.0;
            }
            return;
        }
        let (u, s, vv) = svd_fast(&f);
        let (lo, hi) = (
            1.0 - self.theta_c * (0.6 + 0.4 * p.weak),
            1.0 + self.theta_s * p.weak,
        );
        let lo = if lo.is_finite() { lo.max(0.1) } else { 0.975 };
        let hi = if hi.is_finite() { hi.max(lo) } else { 1.0075 };
        let n = [
            clamp(s[0], lo, hi),
            clamp(s[1], lo, hi),
            clamp(s[2], lo, hi),
        ];
        let det_s = s[0] * s[1] * s[2];
        let det_n = n[0] * n[1] * n[2];
        if !det_s.is_finite() || !det_n.is_finite() || det_n <= 1e-12 {
            p.f = I3;
            return;
        }
        let ratio = det_s / det_n;
        let next_m = if p.m.is_finite() { p.m * ratio } else { 1.0 };
        p.m = if next_m.is_finite() {
            clamp(next_m, 0.6, 1.6)
        } else {
            1.0
        };
        // snow that has come apart holds no tension at all
        if p.m > 1.12 {
            p.f = I3;
        } else {
            let (u0, u1, u2) = (u[0] * n[0], u[1] * n[1], u[2] * n[2]);
            let (u3, u4, u5) = (u[3] * n[0], u[4] * n[1], u[5] * n[2]);
            let (u6, u7, u8) = (u[6] * n[0], u[7] * n[1], u[8] * n[2]);
            p.f = [
                u0 * vv[0] + u1 * vv[1] + u2 * vv[2],
                u0 * vv[3] + u1 * vv[4] + u2 * vv[5],
                u0 * vv[6] + u1 * vv[7] + u2 * vv[8],
                u3 * vv[0] + u4 * vv[1] + u5 * vv[2],
                u3 * vv[3] + u4 * vv[4] + u5 * vv[5],
                u3 * vv[6] + u4 * vv[7] + u5 * vv[8],
                u6 * vv[0] + u7 * vv[1] + u8 * vv[2],
                u6 * vv[3] + u7 * vv[4] + u8 * vv[5],
                u6 * vv[6] + u7 * vv[7] + u8 * vv[8],
            ];
        }
    }
}

/// Snow that follows the air temperature.
pub trait Temper {
    /// Temperature to Stomakhin's table: larger thetas are chunky and wet, smaller powdery and dry.
    fn material(&mut self, t: f32);
}
impl Temper for Bubble {
    fn material(&mut self, t: f32) {
        let p = crate::field::props(t);
        let (coh, wet) = (p.cohesion, p.wet);
        self.m.theta_c = lerp(1.2e-2, 3.2e-2, coh) + 0.02 * wet;
        self.m.theta_s = lerp(1.6e-3, 9.0e-3, coh) + 0.004 * wet;
        self.m.xi = lerp(6.0, 10.0, coh) - 4.0 * wet;
        self.friction = lerp(0.42, 0.75, coh);
    }
}

#[cfg(test)]
mod perf_tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn bench_mpm_stress_and_plastic() {
        let pack = SnowPack::default();
        let n = 4096usize;
        let mut ps: Vec<Particle> = (0..n)
            .map(|i| {
                let a = i as f32 * 0.013;
                Particle {
                    x: v3(a.cos(), 0.2, a.sin()),
                    v: v3(0.0, -1.0, 0.0),
                    c: [0.0; 9],
                    f: [
                        1.0 + 0.02 * a.sin(),
                        0.01 * a.cos(),
                        0.0,
                        -0.01 * a.cos(),
                        0.98,
                        0.01 * a.sin(),
                        0.0,
                        -0.01 * a.sin(),
                        1.01,
                    ],
                    kg: 0.02,
                    vol: 0.0001,
                    m: 0.95 + 0.1 * (i % 3) as f32,
                    weak: 0.7,
                    dens: 200.0,
                    still: 0.0,
                }
            })
            .collect();
        let t_grad = [
            1.01, 0.02, -0.01, -0.015, 0.97, 0.01, 0.005, -0.005, 1.02,
        ];
        let t0 = Instant::now();
        let mut sum = 0.0f32;
        for _ in 0..80 {
            for p in &mut ps {
                let (_, st) = pack.stress(p, 12.0);
                sum += st[0] + st[4] + st[8];
                pack.plastic(p, &t_grad, 0.002);
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("[BENCH mpm] stress_plastic_327k={ms:.3}ms sum={sum:.3}");
    }

    #[test]
    fn mpm_guards_nonfinite_and_zero_vol() {
        let pack = SnowPack::default();
        let mut p = Particle {
            x: v3(0.0, 0.0, 0.0),
            v: v3(0.0, 0.0, 0.0),
            c: [0.0; 9],
            f: I3,
            kg: 0.02,
            vol: 0.0,
            m: 1.0,
            weak: 1.0,
            dens: 200.0,
            still: 0.0,
        };
        let (_, st) = pack.stress(&p, 10.0);
        assert!(st.iter().all(|v| v.is_finite() && *v == 0.0));

        p.vol = 0.0001;
        p.m = f32::NAN;
        let (_, st) = pack.stress(&p, 10.0);
        assert!(st.iter().all(|v| v.is_finite()));

        p.f = [f32::NAN; 9];
        pack.plastic(&mut p, &I3, 0.002);
        assert_eq!(p.f, I3);
        assert!(p.m.is_finite());

        // Extreme theta_c yielding <= 0 singular value clamp must not produce NaN/Inf.
        let extreme = SnowPack {
            theta_c: 2.0,
            theta_s: 0.01,
            xi: 10.0,
        };
        p.f = I3;
        p.m = 1.0;
        extreme.plastic(&mut p, &I3, 0.002);
        assert!(p.f.iter().all(|v| v.is_finite()) && p.m.is_finite());

        let mut b = Bubble::new([32, 32, 32], 256, 0.05, false, pack);
        b.material(f32::NAN);
        assert!(b.m.theta_c.is_finite() && b.m.theta_s.is_finite() && b.m.xi.is_finite());
    }
}
