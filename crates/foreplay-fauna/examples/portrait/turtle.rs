//! A green turtle over a meadow of sea grass. What it looks like is in
//! `foreplay_fauna::turtle`. One unit is the length of its shell.

use crate::dolphin::web;
use crate::garibaldi::noise;
use crate::hummingbird_inside::{BONE, SOFT, look};
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::whale::motes;
use crate::{corner, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::turtle::{BALL, LIMBS, Limb, Rower, back, eyes, head, iris, tail, under};
use std::f32::consts::{PI, TAU};

const SHELL: u16 = 1;
const SKIN: u16 = 2;
const EYE: u16 = 6;
const SAND: u16 = 41;
const GRASS: u16 = 42;

/// Height of the sea bed.
pub const BED: f32 = -0.62;

/// How it lies in the water, and where in a beat its flippers are.
#[derive(Clone, Copy)]
pub struct Pose {
    pub turn: Quat,
    pub put: Vec3,
    pub beat: f32,
    pub look: Vec2,
}

impl Pose {
    pub fn at(&self, p: Vec3) -> Vec3 {
        let c = vec3(0.46, 0.0, 0.0);
        self.put + c + self.turn * (p - c)
    }

    /// Head and neck turn within the shell.
    pub fn neck(&self, p: Vec3) -> Vec3 {
        let much = smooth(0.08, -0.12, p.x);
        let c = vec3(0.06, -0.01, 0.0);
        let turn =
            Quat::from_rotation_y(self.look.x * much) * Quat::from_rotation_z(-self.look.y * much);
        self.at(c + turn * (p - c))
    }

    pub fn limb(&self, limb: Limb, p: Vec3, v: f32) -> Vec3 {
        let by = match limb {
            Limb::Fore(_) => Rower::oar(self.beat - 0.10 * v),
            Limb::Hind(s) => vec3(-0.10 + 0.10 * s, 0.12, 0.0),
        };
        self.at(limb.turned(p, v, by))
    }
}

/// A sheet with its slope measured on the place itself.
fn grown(
    tris: &mut Vec<Tri>,
    kind: u16,
    (nu, nv): (usize, usize),
    out: Vec3,
    f: &(dyn Fn(f32, f32) -> (Vec3, Vec3) + Sync),
) {
    sheet(tris, kind, nu, nv, |u, v| {
        let (e, g) = (0.35 / nu as f32, 0.35 / nv as f32);
        let du = f((u + e).min(1.0), v).0 - f((u - e).max(0.0), v).0;
        let dv = f(u, (v + g).min(1.0)).0 - f(u, (v - g).max(0.0)).0;
        let n = du.cross(dv).normalize_or(out);
        let (p, colour) = f(u, v);
        let mut c = corner(p, if n.dot(out) < 0.0 { -n } else { n }, colour);
        c.uv = vec2(u, v);
        c
    });
}

fn one(tris: &mut Vec<Tri>, pose: &Pose, fine: usize) {
    let up = pose.turn * Vec3::Y;
    for side in [1.0f32, -1.0] {
        grown(tris, SHELL, (4 * fine, 2 * fine), up, &|u, v| {
            let (p, c) = back(u, v, side);
            (pose.at(p), c)
        });
        grown(tris, SKIN, (2 * fine, fine), -up, &|u, v| {
            let (p, c) = under(u, v, side);
            (pose.at(p), c)
        });
        let spot = |x: f32, a: f32| {
            let (p, c) = head(0.40 * x.powf(1.4), a, side);
            (pose.neck(p), c)
        };
        sheet(tris, SKIN, 3 * fine, 2 * fine, |x, a| {
            let (e, g) = (0.0007, 0.0010);
            let dx = spot((x + e).min(1.0), a).0 - spot((x - e).max(0.0), a).0;
            let da = spot(x, (a + g).min(1.0)).0 - spot(x, (a - g).max(0.0)).0;
            let (p, colour) = spot(x, a);
            corner(p, (dx.cross(da) * side).normalize_or(up), colour)
        });
    }
    for limb in LIMBS {
        for face in [1.0f32, -1.0] {
            let spot = |u: f32, v: f32| {
                // Closer rows at both edges.
                let u = 0.5 - 0.5 * (u * PI).cos();
                let (p, c) = limb.at(face, u, v);
                (pose.limb(limb, p, v), c)
            };
            let out = pose.limb(limb, limb.root() + limb.up() * 0.01, 0.6)
                - pose.limb(limb, limb.root(), 0.6);
            let size = if matches!(limb, Limb::Fore(_)) {
                (fine, 3 * fine)
            } else {
                (fine, 2 * fine)
            };
            grown(tris, SKIN, size, out.normalize() * face, &spot);
        }
    }
    sheet(tris, SKIN, 60, 40, |u, v| {
        let (p, c) = tail(u, v);
        let (s, k) = (u * TAU).sin_cos();
        corner(pose.at(p), pose.turn * vec3(0.0, s, k), c)
    });
    for at in eyes() {
        let swing = |p: Vec3| pose.neck(p);
        let c = swing(at);
        sheet(tris, EYE, 60, 40, |u, v| {
            let (s, k) = (v * PI).sin_cos();
            let d = vec3((u * TAU).cos() * s, k, (u * TAU).sin() * s);
            let p = swing(at + d * BALL);
            corner(p, (p - c).normalize(), d)
        });
    }
}

fn dune(x: f32, z: f32) -> f32 {
    let q = vec2(x, z);
    let warp = 0.12 * noise(q * 2.2);
    0.045 * noise(q * 0.9) + 0.0065 * ((x * 0.6 + z + warp) * 46.0).sin() + 0.004 * noise(q * 14.0)
}

/// Sand with ripples, and blades of sea grass in tufts.
fn bed(tris: &mut Vec<Tri>, rng: &mut Rng) {
    let wide = 9.0;
    sheet(tris, SAND, 900, 900, |u, v| {
        let (x, z) = ((u - 0.5) * wide + 0.4, (v - 0.72) * wide);
        let e = 0.004;
        let n = vec3(
            dune(x - e, z) - dune(x + e, z),
            2.0 * e,
            dune(x, z - e) - dune(x, z + e),
        );
        corner(
            vec3(x, BED + dune(x, z), z),
            n.normalize(),
            vec3(0.44, 0.385, 0.285),
        )
    });
    for _ in 0..52_000 {
        let (x, z) = ((rng.next() - 0.5) * 7.5 + 0.4, (rng.next() - 0.76) * 7.0);
        let thick = noise(vec2(x, z) * 1.3 + 3.0) + 0.5 * noise(vec2(x, z) * 4.0);
        if thick < 0.75 * rng.next() - 0.25 {
            continue;
        }
        let long = 0.10 + 0.15 * rng.next();
        let half = 0.0026 + 0.0016 * rng.next();
        let way = rng.next() * TAU;
        let (s, c) = way.sin_cos();
        // All lean with the swell, each a little its own way.
        let lean =
            vec3(0.45 + 0.4 * noise(vec2(x * 1.7, z * 1.7)), 0.0, 0.16) + vec3(s, 0.0, c) * 0.22;
        let foot = vec3(x, BED + dune(x, z) - 0.004, z);
        let old = rng.next();
        let fresh = vec3(0.085, 0.150, 0.030).lerp(vec3(0.200, 0.210, 0.060), rng.next());
        let fresh = fresh.lerp(vec3(0.26, 0.17, 0.08), if old > 0.86 { 0.8 } else { 0.0 });
        let at = |t: f32, w: f32| {
            let p = foot + (Vec3::Y * t * (1.0 - 0.25 * t) + lean * t * t * 0.9) * long;
            p + vec3(c, 0.0, -s) * w * half * (1.0 - t.powi(6))
        };
        let n = vec3(s, 0.35, c).normalize();
        for k in 0..5 {
            let (a, b) = (k as f32 / 5.0, (k + 1) as f32 / 5.0);
            let spot = |t: f32, w: f32| {
                // Tips are grown over with a white crust.
                let crust = smooth(0.55, 1.0, t) * 0.45;
                corner(at(t, w), n, fresh.lerp(vec3(0.42, 0.40, 0.30), crust))
            };
            let (p, q, r, o) = (spot(a, -1.0), spot(a, 1.0), spot(b, 1.0), spot(b, -1.0));
            tris.push(Tri {
                c: [p, q, r],
                kind: GRASS,
            });
            tris.push(Tri {
                c: [p, r, o],
                kind: GRASS,
            });
        }
    }
}

/// How it swims in its pictures.
pub fn first() -> Pose {
    Pose {
        turn: Quat::from_rotation_z(-0.10) * Quat::from_rotation_x(0.16),
        put: Vec3::ZERO,
        beat: 0.90,
        look: vec2(-0.10, 0.10),
    }
}

pub fn build(what: &str, open: u8, fine: usize, rng: &mut Rng) -> Vec<Tri> {
    let mut tris = Vec::new();
    let pose = first();
    if open > 0 {
        crate::turtle_inside::build(&mut tris, &pose, open == 2);
    } else {
        one(&mut tris, &pose, fine);
    }
    if what == "turtle" {
        let far = Pose {
            turn: Quat::from_rotation_y(0.25)
                * Quat::from_rotation_z(-0.18)
                * Quat::from_rotation_x(-0.25),
            put: vec3(1.15, 0.30, -2.1),
            beat: 0.35,
            look: vec2(0.1, 0.0),
        };
        one(&mut tris, &far, fine / 3);
    }
    bed(&mut tris, rng);
    motes(&mut tris, rng);
    tris
}

pub fn matter(kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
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
    let bright = if matches!(kind, SAND | GRASS) {
        1.5
    } else {
        1.05
    };
    let lit = 0.66 + bright * web(c.p) * smooth(0.0, 0.9, c.n.y);
    let near = smooth(0.0011, 0.0002, fine);
    let q = c.p;
    let bumps = |f: f32| {
        let a = vec2(q.x + 0.4 * q.y, q.z + 0.7 * q.y) * f;
        vec3(noise(a), noise(a + 9.0), noise(a + 23.0))
    };
    match kind {
        EYE => make(iris(c.colour), Vec3::ZERO, 0.05, 0.030, c.n),
        SHELL => {
            let g = bumps(420.0) * 0.030 * near;
            make(
                c.colour * lit,
                Vec3::ZERO,
                0.30,
                0.038,
                (c.n + g).normalize(),
            )
        }
        SKIN => {
            let g = bumps(520.0) * 0.045 * near;
            make(
                c.colour * lit,
                Vec3::ZERO,
                0.42,
                0.030,
                (c.n + g).normalize(),
            )
        }
        SAND => {
            let grain = noise(vec2(q.x, q.z) * 400.0) * near + 0.5 * noise(vec2(q.x, q.z) * 30.0);
            make(
                c.colour * lit * (1.0 + 0.16 * grain),
                Vec3::ZERO,
                0.9,
                0.02,
                c.n,
            )
        }
        GRASS => make(c.colour * lit, c.colour * 0.5, 0.45, 0.03, c.n),
        BONE..=SOFT => {
            let mm = Corner {
                p: c.p * 900.0,
                ..*c
            };
            let (colour, rough, gloss, n) = look(kind, &mm);
            make(colour, Vec3::ZERO, rough, gloss, n)
        }
        _ => None,
    }
}
