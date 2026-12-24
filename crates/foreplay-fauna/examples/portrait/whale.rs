//! A blue whale with her calf in open water. What their hide, throat and fins
//! look like is in `foreplay_fauna::whale`. One unit is the length of the cow
//! from snout to the notch of her flukes, 24 m.

use crate::garibaldi::noise;
use crate::hummingbird_inside::{BONE, SOFT, look};
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{corner, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::whale::{BALL, Fin, eyes, fins, flank, iris};
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 1;
const FIN: u16 = 2;
const MOTE: u16 = 3;
const EYE: u16 = 6;
/// Added to the kinds of the calf.
const YOUNG: u16 = 1000;
/// Eight and a half metres beside twenty four.
const SMALL: f32 = 0.36;

/// Light through the waves, drawn together in lines on what lies below.
pub fn net(p: Vec3) -> f32 {
    let q = vec2(p.x + 0.3 * p.y, p.z - 0.2 * p.y) * 9.0;
    let warp = vec2(noise(q * 0.8), noise(q * 0.8 + 31.0)) * 0.8;
    let line = |q: Vec2| (1.0 - noise(q).abs()).powi(9);
    let web = line(q * 1.3 + warp) + line(q * 2.6 - warp + 13.0);
    (web * (1.0 + 0.7 * noise(q * 0.5 + 60.0))).min(2.2)
}

/// Her back is bent by a slow beat of the tail, up and down.
#[derive(Clone, Copy, Debug)]
pub struct Swim {
    pub beat: f32,
    pub phase: f32,
    pub aside: f32,
    pub size: f32,
    pub turn: Quat,
    pub put: Vec3,
}

impl Swim {
    pub fn cow() -> Self {
        Self {
            beat: 0.36,
            phase: 2.45,
            aside: 0.05,
            size: 1.0,
            turn: Quat::from_rotation_x(0.10),
            put: Vec3::ZERO,
        }
    }

    pub fn calf() -> Self {
        Self {
            beat: 0.45,
            phase: 0.4,
            aside: -0.05,
            size: SMALL,
            turn: Quat::from_rotation_z(-0.03) * Quat::from_rotation_x(0.14),
            put: vec3(0.40, 0.150, 0.15),
        }
    }

    pub fn at(&self, p: Vec3) -> Vec3 {
        let up = |x: f32| {
            let t = (x - 0.30).max(0.0);
            self.beat * (0.10 * t + 0.42 * t * t) * (x * 4.2 + self.phase).sin()
        };
        let aside = |x: f32| self.aside * (x - 0.35) * (x - 0.35);
        let e = 0.002;
        let slope = (up(p.x + e) - up(p.x - e)) / (2.0 * e);
        let veer = (aside(p.x + e) - aside(p.x - e)) / (2.0 * e);
        let along = vec3(1.0, slope, veer).normalize();
        let over = vec3(-slope, 1.0, 0.0).normalize();
        let side = along.cross(over);
        let q = vec3(p.x, up(p.x), aside(p.x)) + over * p.y + side * p.z;
        let mid = vec3(0.4, 0.0, 0.0);
        self.turn * (q - mid) * self.size + mid * self.size + self.put
    }

    pub fn way(&self, d: Vec3) -> Vec3 {
        self.turn * d
    }
}

fn slim(p: Vec3, calf: bool) -> Vec3 {
    if calf {
        foreplay_fauna::whale::young(p)
    } else {
        p
    }
}

/// The hide and the fins of one of them.
fn one(tris: &mut Vec<Tri>, swim: Swim, calf: bool, fine: usize) {
    let add = if calf { YOUNG } else { 0 };
    for side in [1.0f32, -1.0] {
        sheet(tris, SKIN + add, 4 * fine, fine + fine / 2, |u, a| {
            let x = u.powf(1.30);
            let at = |x: f32, a: f32| swim.at(slim(flank(x, a, side).0, calf));
            let (e, g) = (0.00012, 0.0008);
            let dx = at((x + e).min(1.0), a) - at((x - e).max(0.0), a);
            let da = at(x, (a + g).min(1.0)) - at(x, (a - g).max(0.0));
            let n = (dx.cross(da) * side).normalize_or(swim.way(Vec3::Y));
            let (p, colour) = flank(x, a, side);
            let mut c = corner(swim.at(slim(p, calf)), n, colour);
            c.uv = vec2(x, a);
            c
        });
    }
    for f in fins() {
        for face in [1.0f32, -1.0] {
            let at = |u: f32, v: f32| swim.at(slim(f.at(face, u, v), calf));
            sheet(tris, FIN + add, 160, 320, |u, v| {
                let u = u * u * (1.6 - 0.6 * u);
                let e = 0.003;
                let du = at((u + e).min(1.0), v) - at((u - e).max(0.0), v);
                let dv = at(u, (v + e).min(1.0)) - at(u, (v - e).max(0.0));
                let out = swim.way(f.out() * face);
                let n = du.cross(dv).normalize_or(out);
                let mut n = if n.dot(out) < 0.0 { -n } else { n };
                if let Fin::Flipper(side) = f.kind() {
                    // The hide runs on from the flank without an edge.
                    let flank = swim.way(vec3(0.0, -0.35, side)).normalize();
                    n = n.lerp(flank, 0.8 * smooth(0.34, 0.10, v)).normalize();
                }
                let mut c = corner(at(u, v), n, f.tint(face, u, v));
                c.uv = vec2(u, v * if f.kind() == Fin::Back { 0.2 } else { 1.0 });
                c
            });
        }
    }
    for at in eyes() {
        sheet(tris, EYE + add, 60, 40, |u, v| {
            let (s, c) = (v * PI).sin_cos();
            let d = vec3((u * TAU).cos() * s, c, (u * TAU).sin() * s);
            let mut e = corner(swim.at(slim(at + d * BALL, calf)), swim.way(d), d);
            e.uv = vec2(u, v);
            e
        });
    }
}

pub struct Whale {
    pub tris: Vec<Tri>,
}

impl Whale {
    pub fn new(open: u8, calf: bool, fine: usize, rng: &mut Rng) -> Self {
        let mut tris = Vec::new();
        if open > 0 {
            crate::whale_inside::build(&mut tris, open == 2);
        } else {
            one(&mut tris, Swim::cow(), false, fine);
        }
        if calf {
            one(&mut tris, Swim::calf(), true, fine / 2);
        }
        // Small life that drifts in the light.
        for _ in 0..900 {
            let r = |rng: &mut Rng| rng.next() - 0.5;
            let at = vec3(0.4 + 2.6 * r(rng), 0.9 * r(rng), 0.25 + 1.3 * rng.next());
            let size = 0.00022 + 0.00035 * rng.next().powi(3);
            sheet(&mut tris, MOTE, 6, 4, |u, v| {
                let (s, c) = (v * PI).sin_cos();
                let d = vec3((u * TAU).cos() * s, c, (u * TAU).sin() * s);
                corner(at + d * size, d, vec3(0.45, 0.55, 0.55))
            });
        }
        Self { tris }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let make = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| {
            Some(Matter {
                colour,
                through: Vec3::ZERO,
                rough,
                gloss,
                n,
                film: Vec2::ZERO,
            })
        };
        let lit = 0.55 + 1.7 * net(c.p) * smooth(0.0, 0.9, c.n.y);
        match kind % YOUNG {
            BONE..=SOFT => {
                let mm = Corner {
                    p: c.p * 900.0,
                    uv: vec2(c.uv.x, c.uv.y * 1000.0),
                    ..*c
                };
                let (colour, rough, gloss, n) = look(kind, &mm);
                make(colour, rough, gloss, n)
            }
            MOTE => make(c.colour, 0.8, 0.02, c.n),
            EYE => make(iris(c.colour), 0.05, 0.030, c.n),
            k => {
                // The finest skin: pits, scuffs and small parasites' marks.
                let q = if k == SKIN {
                    vec2(c.uv.x * 1.0, c.uv.y * 0.19)
                } else {
                    vec2(c.uv.x * 0.05, c.uv.y * 0.13)
                };
                let near = smooth(0.0011, 0.0002, fine);
                let bumps = |f: f32| vec3(noise(q * f), noise(q * f + 9.0), noise(q * f + 23.0));
                let g = bumps(900.0) * 0.07 + bumps(2600.0) * 0.07 * near;
                let mut colour = c.colour * (1.0 + 0.08 * noise(q * 1900.0) * near);
                let pit = smooth(0.62, 0.80, noise(q * 620.0 + 70.0));
                colour *= 1.0 - 0.28 * pit;
                make(colour * lit, 0.40, 0.026, (c.n + g).normalize())
            }
        }
    }
}
