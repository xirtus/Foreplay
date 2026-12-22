//! MLS-MPM snow bubble (Hu et al. 2018) with APIC transfer (Jiang et al. 2015) and the snow
//! plasticity of Stomakhin et al. 2013: fixed-corotated elasticity, singular-value clamp,
//! exponential hardening. A bubble wakes, solves for a few seconds, then hands its mass back.
//!
//! Real time needs softer snow than the film solver: E is set from a target sound speed so that
//! an explicit step stays stable at 2-4 ms, while gravity still only strains the pile slightly.
use crate::util::*;
use foreplay_lattice::mat3::{I3, mm, mt, polar};
pub use foreplay_lattice::mat3::{M3, det, svd};
pub use foreplay_lattice::mpm::{Capsule, Material};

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
        let rho = p.kg / p.vol;
        let hard = (self.xi * (1.0 - p.m)).min(1.0).dexp() * (0.55 + 0.45 * p.weak);
        let e = rho * sound * sound * hard;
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
        (1.0, st)
    }
    /// Clamp the singular values: this is where snow breaks or packs.
    #[inline(always)]
    fn plastic(&self, p: &mut Particle, t: &M3, _dt: f32) {
        let f = mm(t, &p.f);
        let (u, s, vv) = svd(&f);
        let (lo, hi) = (
            1.0 - self.theta_c * (0.6 + 0.4 * p.weak),
            1.0 + self.theta_s * p.weak,
        );
        let n = [
            clamp(s[0], lo, hi),
            clamp(s[1], lo, hi),
            clamp(s[2], lo, hi),
        ];
        let ratio = (s[0] * s[1] * s[2]) / (n[0] * n[1] * n[2]);
        p.m = clamp(p.m * ratio, 0.6, 1.6);
        // snow that has come apart holds no tension at all
        if p.m > 1.12 {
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
    }
}

/// Snow that follows the air temperature.
pub trait Temper {
    /// Temperature to Stomakhin's table: larger thetas are chunky and wet, smaller powdery and dry.
    fn material(&mut self, t: f32);
}
impl Temper for Bubble {
    fn material(&mut self, t: f32) {
        let coh = crate::field::props(t).cohesion;
        let wet = crate::field::props(t).wet;
        self.m.theta_c = lerp(1.2e-2, 3.2e-2, coh) + 0.02 * wet;
        self.m.theta_s = lerp(1.6e-3, 9.0e-3, coh) + 0.004 * wet;
        self.m.xi = lerp(6.0, 10.0, coh) - 4.0 * wet;
        self.friction = lerp(0.42, 0.75, coh);
    }
}
