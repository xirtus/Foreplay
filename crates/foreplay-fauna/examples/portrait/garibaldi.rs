//! A garibaldi over a reef: body, gill cover, mouth, scales and rayed fins,
//! laid out from traced photographs (CC0) and an X ray. One unit is the
//! length from its snout to the root of its tail.

use super::trace::{Corner, Matter, Rng, Tri};
use super::{corner, sheet, smooth};
use crate::hummingbird_inside::{BONE, SOFT, look};
use bevy_math::{Vec2, Vec3, vec2, vec3};
pub use foreplay_fauna::garibaldi::noise;
use foreplay_fauna::garibaldi::{self, BALL, Fan, eyes, fins};
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 1;
const FIN: u16 = 2;
const EYE: u16 = 3;
const ROCK: u16 = 4;
const WEED: u16 = 5;

/// Swimming: its rear sweeps aside.
pub fn swim(p: Vec3) -> Vec3 {
    let t = (p.x - 0.35).max(0.0);
    vec3(
        p.x - 0.10 * t * t * t,
        p.y,
        p.z + 0.30 * t * t - 0.10 * t * t * t,
    )
}

fn fan(tris: &mut Vec<Tri>, f: &Fan) {
    let at = |u: f32, v: f32| {
        let (p, ray) = f.at(u, v);
        (swim(p), ray)
    };
    sheet(tris, FIN, f.nu, 150, |u, v| {
        let e = 0.0012;
        let du = at((u + e).min(1.0), v).0 - at((u - e).max(0.0), v).0;
        let dv = at(u, (v + e).min(1.0)).0 - at(u, (v - e).max(0.0)).0;
        let (p, ray) = at(u, v);
        let mut c = corner(p, du.cross(dv).normalize_or(f.out), f.dye(u, v));
        c.uv = vec2(ray, v);
        c
    });
}

/// The left flank or the right one, bent as it swims.
fn flank(x: f32, a: f32, side: f32) -> (Vec3, Vec3) {
    let (p, colour) = garibaldi::flank(x, a, side);
    (swim(p), colour)
}

pub struct Garibaldi {
    pub tris: Vec<Tri>,
    eye: [Vec3; 2],
}

impl Garibaldi {
    /// `open` shows it without its skin: 1 to the muscles, 2 with its left side
    /// opened to the organs.
    pub fn new(open: u8, rng: &mut Rng) -> Self {
        let mut tris = Vec::new();
        if open > 0 {
            crate::garibaldi_inside::build(&mut tris, open == 2);
        }
        for side in [1.0f32, -1.0] {
            if open > 0 {
                break;
            }
            // The far side is hardly seen.
            let (nu, nv) = if side > 0.0 { (1900, 1100) } else { (500, 300) };
            let x = |u: f32| 1.02 * u.powf(1.35);
            sheet(&mut tris, SKIN, nu, nv, |u, v| {
                let (e, g) = (0.45 / nu as f32, 0.45 / nv as f32);
                let (p, colour) = flank(x(u), v, side);
                let du =
                    flank(x((u + e).min(1.0)), v, side).0 - flank(x((u - e).max(0.0)), v, side).0;
                let dv =
                    flank(x(u), (v + g).min(1.0), side).0 - flank(x(u), (v - g).max(0.0), side).0;
                let mut c = corner(p, du.cross(dv).normalize_or(Vec3::Z) * side, colour);
                c.uv = vec2(x(u), v);
                c
            });
        }
        fins(|side, f| {
            // The near breast fin would hide the organs.
            if open < 2 || side != Some(1.0) {
                fan(&mut tris, f);
            }
        });
        let eye = eyes();
        for (k, at) in eye.iter().enumerate() {
            sheet(&mut tris, EYE + (k as u16) * 16, 64, 48, |u, v| {
                let ((s, c), (t, q)) = ((u * TAU).sin_cos(), (v * PI).sin_cos());
                let n = vec3(t * c, q, t * s);
                corner(*at + n * BALL, n, Vec3::ZERO)
            });
        }
        reef(&mut tris, rng);
        Self { tris, eye }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let plain = |colour: Vec3, rough: f32, gloss: f32| Matter {
            colour,
            through: Vec3::ZERO,
            rough,
            gloss,
            n: c.n,
            film: Vec2::ZERO,
        };
        // Bright nets that waves throw down through the water.
        let net = 0.72 + 0.62 * ripple(c.p) * smooth(-0.2, 0.7, c.n.y);
        Some(match kind {
            BONE..=SOFT => {
                let mm = Corner {
                    p: c.p * 250.0,
                    uv: vec2(c.uv.x, c.uv.y * 1000.0),
                    ..*c
                };
                let (colour, rough, gloss, n) = look(kind, &mm);
                Matter {
                    n,
                    ..plain(colour, rough, gloss)
                }
            }
            SKIN => {
                let grain = 1.0
                    + 0.10
                        * noise(vec2(c.uv.x, c.uv.y * 0.6) * 900.0)
                        * smooth(0.003, 0.0005, fine);
                plain(
                    c.colour * net * grain,
                    0.50 + 0.08 * noise(c.uv * 60.0),
                    0.026,
                )
            }
            FIN => {
                let (ray, v) = (c.uv.x, c.uv.y);
                let thin = (0.30 + 0.38 * v) * (1.0 - 0.60 * ray);
                Matter {
                    through: c.colour * vec3(1.05, 1.5, 1.2) * thin * 1.25 * net,
                    ..plain(c.colour * (1.0 - 0.45 * thin) * net, 0.40, 0.026)
                }
            }
            ROCK => plain(
                c.colour * (0.65 + 0.9 * ripple(c.p) * smooth(0.0, 0.8, c.n.y)),
                0.75,
                0.025,
            ),
            WEED => Matter {
                through: c.colour * 0.55,
                ..plain(c.colour * net, 0.45, 0.028)
            },
            _ => {
                let k = usize::from((kind - EYE) / 16);
                let q = (c.p - self.eye[k]) / BALL;
                let side = if k == 0 { 1.0 } else { -1.0 };
                // It looks a little ahead.
                let look = vec3(-0.22, 0.02, side).normalize();
                let e = look.cross(Vec3::Y).normalize();
                let flat = vec2(q.dot(e), q.dot(e.cross(look)));
                let rho = flat.length();
                let turn = flat.y.atan2(flat.x);
                let lines = 0.75 + 0.5 * noise(vec2(turn * 14.0, rho * 6.0)).abs();
                let teal = vec3(0.040, 0.19, 0.21) * lines;
                let dark = vec3(0.016, 0.030, 0.045);
                let mut colour = dark.lerp(teal, smooth(0.44, 0.50, rho) * smooth(0.60, 0.52, rho));
                colour = colour.lerp(vec3(0.10, 0.050, 0.022), 0.85 * smooth(0.66, 0.82, rho));
                colour = colour.lerp(
                    vec3(0.20, 0.24, 0.16),
                    0.6 * smooth(0.37, 0.39, rho) * smooth(0.43, 0.41, rho),
                );
                colour *= smooth(0.355, 0.375, rho).max(0.02);
                plain(colour, 0.03, 0.035)
            }
        })
    }
}

pub fn ripple(p: Vec3) -> f32 {
    let q = vec2(p.x + 0.35 * p.y, p.z - 0.2 * p.y) * 5.2;
    let warp = vec2(noise(q * 0.9), noise(q * 0.9 + 31.0)) * 0.9;
    let line = |q: Vec2| (1.0 - noise(q).abs()).powi(7);
    (line(q + warp) + line(q * 1.7 - warp + 13.0)).min(1.4)
}

/// Rock under a crust of pink algae, with tufts and blades of weed.
fn reef(tris: &mut Vec<Tri>, rng: &mut Rng) {
    let high = |p: Vec2| {
        let mut y =
            -0.86 + 0.20 * noise(p * 0.9 + 3.0) + 0.12 * noise(p * 2.3) + 0.055 * noise(p * 5.9);
        y += 0.020 * noise(p * 17.0) + 0.008 * noise(p * 47.0) + 0.003 * noise(p * 130.0);
        // It climbs behind the fish.
        y + 0.42 * smooth(-0.9, -3.6, p.y) + 0.16 * smooth(0.9, 2.2, p.x)
    };
    let place = |u: f32, v: f32| {
        let far = |t: f32| (t * 2.0 - 1.0) * (0.7 + 2.6 * (t * 2.0 - 1.0).powi(2));
        vec2(0.5 + far(u), -1.0 + far(v))
    };
    sheet(tris, ROCK, 900, 900, |u, v| {
        let p = place(u, v);
        let e = 0.003;
        let n = vec3(
            high(p - Vec2::X * e) - high(p + Vec2::X * e),
            2.0 * e,
            high(p - Vec2::Y * e) - high(p + Vec2::Y * e),
        );
        let crust = noise(p * 4.1 + 17.0) + 0.5 * noise(p * 13.0);
        let olive = vec3(0.115, 0.095, 0.040) * (1.0 + 0.5 * noise(p * 29.0));
        let pink = vec3(0.36, 0.135, 0.190) * (1.0 + 0.4 * noise(p * 41.0));
        let pale = vec3(0.42, 0.38, 0.32);
        let colour = olive
            .lerp(pink, smooth(-0.05, 0.25, crust))
            .lerp(pale, 0.7 * smooth(0.45, 0.62, noise(p * 9.0 - 8.0)));
        corner(vec3(p.x, high(p), p.y), n.normalize(), colour)
    });
    // Tufts: many small blades that lean with the swell.
    for _ in 0..1500 {
        let at = place(rng.next(), rng.next());
        if noise(at * 2.1 + 5.0) < -0.15 {
            continue;
        }
        let kind = noise(at * 1.3 - 9.0);
        let (tint, tall, wide) = if kind > 0.25 {
            (vec3(0.30, 0.050, 0.060), 0.09, 0.0045)
        } else if kind > -0.2 {
            (vec3(0.20, 0.145, 0.030), 0.15, 0.0085)
        } else {
            (vec3(0.30, 0.17, 0.20), 0.055, 0.0040)
        };
        let base = vec3(at.x, high(at) - 0.004, at.y);
        for _ in 0..16 {
            let a = rng.next() * TAU;
            let out = vec3(a.cos(), 0.0, a.sin());
            let long = tall * (0.5 + 0.8 * rng.next());
            let lean = out * (0.35 + 0.6 * rng.next()) + vec3(0.35, 0.0, 0.05);
            let side = vec3(-a.sin(), 0.0, a.cos());
            let shade = tint * (0.6 + 0.8 * rng.next());
            let turn = rng.next() * TAU;
            sheet(tris, WEED, 2, 9, |u, v| {
                let mid = base
                    + out * 0.012
                    + (Vec3::Y * v + lean * v * v * 0.8 + side * 0.12 * (v * 6.0 + turn).sin() * v)
                        * long;
                let half = wide * (v * PI * 0.92 + 0.15).sin().max(0.0);
                let n = (out + Vec3::Y * 0.4).normalize();
                corner(
                    mid + side * half * (u * 2.0 - 1.0),
                    n,
                    shade * (0.55 + 0.6 * v),
                )
            });
        }
    }
}
