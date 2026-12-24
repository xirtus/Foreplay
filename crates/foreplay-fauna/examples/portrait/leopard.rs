//! A leopard shark over rippled sand and eelgrass. Outline, fins and the order
//! of its saddles and spots are measured on a photograph of a stranded one
//! (iNaturalist, CC0). One unit is its length from snout to tail tip.

use crate::garibaldi::{noise, ripple};
use crate::hummingbird_inside::{BONE, SOFT, look};
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::leopard::{BALL, Blade, eyes, fins, flank, iris};
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 1;
const FIN: u16 = 2;
pub const SAND: u16 = 4;
pub const GRASS: u16 = 5;
const EYE: u16 = 6;

/// It swims in one long bend that grows towards the tail.
pub fn swim(p: Vec3) -> Vec3 {
    let wide = |x: f32| (0.010 - 0.020 * x + 0.085 * x * x) * (x * TAU * 0.92 + 2.0).sin();
    let turn = (wide(p.x + 0.002) - wide(p.x - 0.002)) / 0.004;
    let side = vec2(-turn, 1.0).normalize();
    vec3(p.x + side.x * p.z, p.y, wide(p.x) + side.y * p.z)
}

fn blade(tris: &mut Vec<Tri>, f: &Blade) {
    for side in [1.0f32, -1.0] {
        let at = |u: f32, v: f32| swim(f.at(side, u, v));
        sheet(tris, FIN, 110, 160, |u, v| {
            let u = u * u;
            let e = 0.003;
            let du = at((u + e).min(1.0), v) - at((u - e).max(0.0), v);
            let dv = at(u, (v + e).min(1.0)) - at(u, (v - e).max(0.0));
            let n = du.cross(dv).normalize_or(f.out * side);
            let n = if n.dot(f.out * side) < 0.0 { -n } else { n };
            let mut c = corner(at(u, v), n, (f.tint)(f.drawn(u, v), u));
            c.uv = vec2(u, v);
            c
        });
    }
}

pub struct Leopard {
    pub tris: Vec<Tri>,
    eye: [Vec3; 2],
}

impl Leopard {
    /// `open` shows it without its skin: 1 to the muscles, 2 with its left side
    /// opened to the organs.
    pub fn new(open: u8, rng: &mut Rng) -> Self {
        let mut tris = Vec::new();
        if open > 0 {
            crate::leopard_inside::build(&mut tris, open == 2);
        }
        for side in [1.0f32, -1.0] {
            if open > 0 {
                break;
            }
            sheet(&mut tris, SKIN, 1500, 420, |u, a| {
                let x = u.powf(1.35);
                let at = |x: f32, a: f32| swim(flank(x, a, side).0);
                let (e, g) = (0.00035, 0.0012);
                let dx = at((x + e).min(1.0), a) - at((x - e).max(0.0), a);
                let da = at(x, (a + g).min(1.0)) - at(x, (a - g).max(0.0));
                let n = (dx.cross(da) * side).normalize_or(Vec3::Y);
                let (p, colour) = flank(x, a, side);
                let mut c = corner(swim(p), n, colour);
                c.uv = vec2(x, a);
                c
            });
        }
        let eye = eyes();
        for (i, at) in eye.into_iter().enumerate() {
            sheet(&mut tris, EYE + 8 * i as u16, 60, 40, |u, v| {
                let d = vec3(
                    (u * TAU).cos() * (v * PI).sin(),
                    (v * PI).cos(),
                    (u * TAU).sin() * (v * PI).sin(),
                );
                corner(swim(at + d * BALL), d, d)
            });
        }
        if open == 0 {
            fins(|_, f| blade(&mut tris, f));
        }
        bottom(&mut tris, rng);
        Self { tris, eye }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let make = |colour: Vec3, through: Vec3, rough: f32, gloss: f32, n: Vec3| {
            Some(Matter {
                colour,
                through,
                rough,
                gloss,
                n,
                film: Vec2::ZERO,
            })
        };
        let net = 0.66 + 0.80 * ripple(c.p * 2.2) * smooth(-0.1, 0.8, c.n.y);
        match kind {
            BONE..=SOFT => {
                let mm = Corner {
                    p: c.p * 900.0,
                    uv: vec2(c.uv.x, c.uv.y * 1000.0),
                    ..*c
                };
                let (colour, rough, gloss, n) = look(kind, &mm);
                make(colour, Vec3::ZERO, rough, gloss, n)
            }
            SKIN | FIN => {
                // Skin of tiny teeth: a sheen that runs along it.
                let q = if kind == SKIN {
                    vec2(c.uv.x * 900.0, c.uv.y * 260.0)
                } else {
                    c.uv * 180.0
                };
                let near = smooth(0.0012, 0.0002, fine);
                let g = vec3(noise(q * vec2(1.0, 2.0)), noise(q + 9.0), noise(q + 23.0))
                    * (0.05 + 0.13 * near);
                let grain = 1.0 + 0.10 * near * noise(q * 1.3 + 5.0) + 0.05 * noise(q * 0.3);
                let thin = if kind == FIN {
                    smooth(0.55, 1.0, c.uv.x) * 0.30
                } else {
                    0.0
                };
                make(
                    c.colour * net * grain,
                    c.colour * thin * net,
                    0.42,
                    0.034,
                    (c.n + g).normalize(),
                )
            }
            SAND | GRASS => ground(kind, c, fine),
            _ => {
                let i = usize::from((kind - EYE) / 8);
                let _ = self.eye[i];
                // The way out from the ball is kept in its colour.
                let colour = iris(c.colour);
                make(colour, Vec3::ZERO, 0.06, 0.040, c.n)
            }
        }
    }
}

/// What the sand and the eelgrass of [`bottom`] are made of.
pub fn ground(kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
    let (colour, through, rough, gloss, n) = if kind == SAND {
        let p = vec2(c.p.x, c.p.z);
        let near = smooth(0.004, 0.0006, fine);
        let k = noise(p * 900.0);
        let g = vec3(k, 0.0, noise(p * 900.0 + 31.0)) * 0.35 * near;
        let speck = 1.0 + near * 0.45 * k + 0.10 * noise(p * 60.0);
        let colour = c.colour * speck * (0.66 + 0.74 * ripple(c.p * 2.2));
        (colour, Vec3::ZERO, 0.8, 0.025, (c.n + g).normalize())
    } else {
        let net = 0.66 + 0.80 * ripple(c.p * 2.2) * smooth(-0.1, 0.8, c.n.y);
        (c.colour * net, c.colour * 0.7, 0.45, 0.028, c.n)
    };
    Some(Matter {
        colour,
        through,
        rough,
        gloss,
        n,
        film: Vec2::ZERO,
    })
}

/// Sand in ripples, with shells, and eelgrass further back.
pub fn bottom(tris: &mut Vec<Tri>, rng: &mut Rng) {
    let high = |p: Vec2| {
        let bend = p + vec2(noise(p * 1.7), noise(p * 1.7 + 5.0)) * 0.16;
        let wave = (bend.x * 0.85 + bend.y * 0.52) * TAU / 0.105;
        let crest = 0.5 + 0.5 * wave.sin();
        -0.225
            + 0.016 * crest.powf(1.5) * (0.75 + 0.35 * noise(p * 2.6))
            + 0.030 * noise(p * 0.9)
            + 0.0020 * noise(p * 26.0)
            + 0.0008 * noise(p * 90.0)
    };
    let place = |u: f32, v: f32| {
        let far = |t: f32| (t * 2.0 - 1.0) * (0.55 + 5.2 * (t * 2.0 - 1.0).powi(4));
        vec2(0.5 + far(u), -0.3 + far(v))
    };
    sheet(tris, SAND, 1300, 1300, |u, v| {
        let p = place(u, v);
        let e = 0.0014;
        let n = vec3(
            high(p - Vec2::X * e) - high(p + Vec2::X * e),
            2.0 * e,
            high(p - Vec2::Y * e) - high(p + Vec2::Y * e),
        );
        let dark = smooth(0.2, 0.9, noise(p * 5.0 + 2.0)) * 0.25;
        corner(
            vec3(p.x, high(p), p.y),
            n.normalize(),
            vec3(0.27, 0.215, 0.140) * (1.0 - dark),
        )
    });
    for _ in 0..5200 {
        let at = vec2(0.5 + (rng.next() - 0.5) * 7.0, -0.75 - 4.5 * rng.next());
        if noise(at * 1.1 + 3.0) + 0.35 * noise(at * 3.0) < 0.02 + 0.5 * smooth(-1.3, -0.7, at.y) {
            continue;
        }
        let long = 0.28 + 0.42 * rng.next();
        let a = rng.next() * TAU;
        let side = vec3(a.cos(), 0.0, a.sin());
        let lean = vec3(
            0.35 + 0.25 * noise(at * 2.0),
            0.0,
            0.18 * noise(at * 2.0 + 9.0),
        ) + (vec3(rng.next(), 0.0, rng.next()) - 0.5) * 0.30;
        let (turn, tint) = (rng.next() * TAU, 0.6 + 0.8 * rng.next());
        let base = vec3(at.x, high(at) - 0.004, at.y);
        sheet(tris, GRASS, 1, 14, |u, v| {
            let mid = base
                + (Vec3::Y * v * (1.0 - 0.18 * v)
                    + lean * v * v
                    + vec3(side.z, 0.0, side.x) * 0.05 * (v * 7.0 + turn).sin() * v)
                    * long;
            let w = 0.0042 * smooth(1.0, 0.85, v).max(0.15);
            let n = (side.cross(Vec3::Y) + Vec3::Y * 0.3).normalize();
            corner(
                mid + side * w * (u * 2.0 - 1.0),
                n,
                vec3(0.085, 0.150, 0.030).lerp(vec3(0.17, 0.16, 0.055), 0.6 * v) * tint,
            )
        });
    }
    // Bits of shell.
    for _ in 0..260 {
        let at = vec2(
            0.5 + (rng.next() - 0.5) * 2.6,
            -0.2 + (rng.next() - 0.5) * 2.2,
        );
        let r = 0.003 + 0.006 * rng.next() * rng.next();
        let (a, b) = (rng.next() * TAU, 0.3 + 0.7 * rng.next());
        let base = vec3(at.x, high(at) + 0.0004, at.y);
        let shade = 0.6 + 0.6 * rng.next();
        sheet(tris, SAND, 14, 6, |u, v| {
            let t = u * TAU;
            let d = vec3(t.cos(), 0.0, t.sin() * b) * v * r;
            let d = vec3(
                d.x * a.cos() - d.z * a.sin(),
                0.30 * r * (1.0 - v * v),
                d.x * a.sin() + d.z * a.cos(),
            );
            corner(
                base + d,
                (d * vec3(0.9, 1.0, 0.9) + Vec3::Y * r * 0.7).normalize(),
                vec3(0.62, 0.56, 0.48) * shade,
            )
        });
    }
}
