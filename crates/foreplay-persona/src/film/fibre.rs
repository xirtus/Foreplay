// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How one hair scatters light: the glint off its scales (R), the light through
//! it (TT), the coloured glint off its far wall (TRT) and what is left.
//!
//! After Marschner et al. 2003, d'Eon et al. 2011 and Chiang et al. 2016
//! (doi:10.1111/cgf.12830), whose fits for roughness and colour are used.

use bevy_math::Vec3;
use std::f32::consts::{PI, TAU};

const LOBES: usize = 4;
/// Bend of light in keratin.
const ETA: f32 = 1.55;

fn sq(x: f32) -> f32 {
    x * x
}

fn safe_sqrt(x: f32) -> f32 {
    x.max(0.0).sqrt()
}

/// ln of the modified Bessel function I0.
fn ln_i0(x: f32) -> f32 {
    if x > 12.0 {
        return x + 0.5 * (-(TAU.ln()) + (1.0 / x).ln() + 1.0 / (8.0 * x));
    }
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..18 {
        term *= sq(x / (2.0 * k as f32));
        sum += term;
    }
    sum.ln()
}

/// Spread along the hair.
fn along(cos_i: f32, cos_o: f32, sin_i: f32, sin_o: f32, v: f32) -> f32 {
    let (a, b) = (cos_i * cos_o / v, sin_i * sin_o / v);
    if v <= 0.1 {
        (ln_i0(a) - b - 1.0 / v + std::f32::consts::LN_2 + (1.0 / (2.0 * v)).ln()).exp()
    } else {
        ln_i0(a).exp() * (-b).exp() / ((1.0 / v).sinh() * 2.0 * v)
    }
}

fn logistic_cdf(x: f32, s: f32) -> f32 {
    1.0 / (1.0 + (-x / s).exp())
}

/// Spread around the hair, cut to one turn.
fn around(x: f32, s: f32) -> f32 {
    let e = (-x.abs() / s).exp();
    e / (s * sq(1.0 + e)) / (logistic_cdf(PI, s) - logistic_cdf(-PI, s))
}

fn draw_around(u: f32, s: f32) -> f32 {
    let (a, k) = (logistic_cdf(-PI, s), logistic_cdf(PI, s) - logistic_cdf(-PI, s));
    (-s * (1.0 / (u * k + a) - 1.0).ln()).clamp(-PI, PI)
}

fn fresnel(cos_i: f32) -> f32 {
    let c = cos_i.clamp(0.0, 1.0);
    let s = safe_sqrt(1.0 - c * c) / ETA;
    let ct = safe_sqrt(1.0 - s * s);
    let (a, b) = ((ETA * c - ct) / (ETA * c + ct), (c - ETA * ct) / (c + ETA * ct));
    0.5 * (a * a + b * b)
}

/// One hair met by a ray. Directions are in its frame: x along the hair.
#[derive(Debug, Clone, Copy)]
pub(super) struct Fibre {
    h: f32,
    gamma: f32,
    sigma: Vec3,
    v: [f32; LOBES],
    s: f32,
    tilt: [(f32, f32); 3],
}

impl Fibre {
    /// `colour` is what a thick bundle of such hairs looks like; `rough` is the
    /// roughness along and around the hair.
    pub fn new(h: f32, colour: Vec3, rough: [f32; 2]) -> Self {
        let [m, n] = rough;
        let fit = 5.969 - 0.215 * n + 2.532 * n * n - 10.73 * n.powi(3) + 5.574 * n.powi(4) + 0.245 * n.powi(5);
        let sigma = colour.clamp(Vec3::splat(0.002), Vec3::splat(0.98)).map(|c| sq(c.ln() / fit));
        let v0 = sq(0.726 * m + 0.812 * m * m + 3.7 * m.powi(20));
        let s = (PI / 8.0).sqrt() * (0.265 * n + 1.194 * n * n + 5.372 * n.powi(22));
        // The scales lean two degrees toward the tip.
        let s0 = 2f32.to_radians().sin();
        let c0 = safe_sqrt(1.0 - s0 * s0);
        let (s1, c1) = (2.0 * c0 * s0, c0 * c0 - s0 * s0);
        let (s2, c2) = (2.0 * c1 * s1, c1 * c1 - s1 * s1);
        Self {
            h,
            gamma: h.clamp(-1.0, 1.0).asin(),
            sigma,
            v: [v0, 0.25 * v0, 4.0 * v0, 4.0 * v0],
            s,
            tilt: [(s0, c0), (s1, c1), (s2, c2)],
        }
    }

    /// Share of the light in each lobe, and the angle the light turns inside.
    fn shares(&self, sin_o: f32, cos_o: f32) -> ([Vec3; LOBES], f32) {
        let cos_t = safe_sqrt(1.0 - sq(sin_o / ETA));
        let etap = safe_sqrt(ETA * ETA - sin_o * sin_o) / cos_o.max(1e-4);
        let sin_g = (self.h / etap).clamp(-1.0, 1.0);
        let cos_g = safe_sqrt(1.0 - sin_g * sin_g);
        let t = (self.sigma * (-2.0 * cos_g / cos_t.max(1e-4))).exp();
        let f = fresnel(cos_o * safe_sqrt(1.0 - self.h * self.h));
        let a1 = sq(1.0 - f) * t;
        let a2 = a1 * t * f;
        let rest = a2 * f * t / (Vec3::ONE - t * f);
        ([Vec3::splat(f), a1, a2, rest], sin_g.asin())
    }

    fn turn(p: usize, gamma_o: f32, gamma_t: f32) -> f32 {
        2.0 * p as f32 * gamma_t - 2.0 * gamma_o + p as f32 * PI
    }

    fn tilted(&self, p: usize, sin_o: f32, cos_o: f32) -> (f32, f32) {
        let (s, c) = match p {
            0 => {
                let (s, c) = self.tilt[1];
                (sin_o * c - cos_o * s, cos_o * c + sin_o * s)
            }
            1 => {
                let (s, c) = self.tilt[0];
                (sin_o * c + cos_o * s, cos_o * c - sin_o * s)
            }
            2 => {
                let (s, c) = self.tilt[2];
                (sin_o * c + cos_o * s, cos_o * c - sin_o * s)
            }
            _ => (sin_o, cos_o),
        };
        (s, c.abs())
    }

    fn odds(a: &[Vec3; LOBES]) -> [f32; LOBES] {
        let y = a.map(|a| a.element_sum());
        let sum: f32 = y.iter().sum::<f32>().max(1e-6);
        y.map(|y| y / sum)
    }

    /// Light passed from `wi` to `wo`, times the cosine, and the odds that
    /// [`Self::sample`] picks `wi`.
    pub fn eval(&self, wo: Vec3, wi: Vec3) -> (Vec3, f32) {
        let (sin_o, sin_i) = (wo.x, wi.x);
        let (cos_o, cos_i) = (safe_sqrt(1.0 - sin_o * sin_o), safe_sqrt(1.0 - sin_i * sin_i));
        let phi = wi.z.atan2(wi.y) - wo.z.atan2(wo.y);
        let (a, gt) = self.shares(sin_o, cos_o);
        let odds = Self::odds(&a);
        let mut f = Vec3::ZERO;
        let mut pdf = 0.0;
        for p in 0..LOBES {
            let (s, c) = self.tilted(p, sin_o, cos_o);
            let m = along(cos_i, c, sin_i, s, self.v[p]);
            let n = if p < 3 {
                let d = (phi - Self::turn(p, self.gamma, gt) + PI).rem_euclid(TAU) - PI;
                around(d, self.s)
            } else {
                1.0 / TAU
            };
            f += a[p] * (m * n);
            pdf += odds[p] * m * n;
        }
        (f, pdf)
    }

    pub fn sample(&self, wo: Vec3, u: [f32; 4]) -> Vec3 {
        let sin_o = wo.x;
        let cos_o = safe_sqrt(1.0 - sin_o * sin_o);
        let (a, gt) = self.shares(sin_o, cos_o);
        let odds = Self::odds(&a);
        let mut p = 0;
        let mut left = u[0];
        while p < LOBES - 1 && left >= odds[p] {
            left -= odds[p];
            p += 1;
        }
        let (s, c) = self.tilted(p, sin_o, cos_o);
        let v = self.v[p];
        let u1 = u[1].max(1e-5);
        let ct = 1.0 + v * (u1 + (1.0 - u1) * (-2.0 / v).exp()).ln();
        let sin_i = (-ct * s + safe_sqrt(1.0 - ct * ct) * (TAU * u[2]).cos() * c).clamp(-1.0, 1.0);
        let cos_i = safe_sqrt(1.0 - sin_i * sin_i);
        let d = if p < 3 {
            Self::turn(p, self.gamma, gt) + draw_around(u[3], self.s)
        } else {
            TAU * u[3]
        };
        let phi = wo.z.atan2(wo.y) + d;
        Vec3::new(sin_i, cos_i * phi.cos(), cos_i * phi.sin())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hair that swallows nothing returns all the light, and the odds add
    /// up to one.
    #[test]
    fn no_light_is_made_or_lost() {
        let mut r = crate::film::Dice::new(9);
        for rough in [[0.2, 0.3], [0.35, 0.5]] {
            for wo in [Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.6, 0.0, 0.8)] {
                let (mut light, mut odds) = (0.0, 0.0);
                let n = 60_000;
                for _ in 0..n {
                    let mut f = Fibre::new(2.0 * r.f() - 1.0, Vec3::ONE, rough);
                    f.sigma = Vec3::ZERO;
                    let (z, a) = (2.0 * r.f() - 1.0, TAU * r.f());
                    let s = safe_sqrt(1.0 - z * z);
                    let (e, p) = f.eval(wo, Vec3::new(z, s * a.cos(), s * a.sin()));
                    light += e.x * 2.0 * TAU / n as f32;
                    odds += p * 2.0 * TAU / n as f32;
                }
                assert!((light - 1.0).abs() < 0.06, "{light}");
                assert!((odds - 1.0).abs() < 0.06, "{odds}");
            }
        }
    }

    #[test]
    fn drawn_directions_follow_the_odds() {
        let mut r = crate::film::Dice::new(4);
        let f = Fibre::new(0.3, Vec3::new(0.6, 0.3, 0.1), [0.3, 0.3]);
        let wo = Vec3::new(0.2, 0.9, 0.3).normalize();
        // The mean of 1 / odds over the draws is the size of the sphere.
        let n = 200_000;
        let mut whole = 0.0;
        for _ in 0..n {
            let wi = f.sample(wo, [r.f(), r.f(), r.f(), r.f()]);
            let (e, p) = f.eval(wo, wi);
            assert!((wi.length() - 1.0).abs() < 1e-3 && e.is_finite());
            if wi.x.abs() < 0.5 {
                whole += (1.0 / p).min(1e4) / n as f32;
            }
        }
        assert!((whole / TAU - 1.0).abs() < 0.25, "{whole}");
    }
}
