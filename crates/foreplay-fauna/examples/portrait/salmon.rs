//! Sockeye salmon on their way up a clear river, over its cobbles. Outline,
//! jaws and fins are measured from photographs in the public domain (CC0).
//! One unit is the length from its snout to the root of its tail.

use super::trace::{Corner, Matter, Rng, Tri};
use super::{corner, sheet, smooth};
use crate::garibaldi::ripple;
use crate::hummingbird_inside::{BONE, SOFT, look};
use crate::macaw::tube;
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::garibaldi::{Fan, noise};
use foreplay_fauna::salmon::{self, BALL, dye, eyes, fins, gape, iris, jaw, teeth};
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 1;
const FIN: u16 = 2;
const ROCK: u16 = 3;
const WEED: u16 = 4;
const TOOTH: u16 = 5;
const GUM: u16 = 6;
const JAW: u16 = 7;
/// Of every fish two, left and right.
const EYE: u16 = 64;

/// Swimming: a wave runs back along it.
pub fn swim(p: Vec3) -> Vec3 {
    let t = (p.x - 0.30).max(0.0);
    vec3(
        p.x - 0.06 * t * t,
        p.y,
        p.z + 0.36 * t * t - 0.33 * t * t * t - 0.035 * (0.30 - p.x).max(0.0),
    )
}

/// The same wave half a beat later.
fn other(p: Vec3) -> Vec3 {
    let q = swim(p);
    vec3(q.x, q.y, 2.0 * p.z - q.z)
}

pub struct Salmon {
    pub tris: Vec<Tri>,
    /// Middle, gaze and size of every eye.
    eye: Vec<(Vec3, Vec3, f32)>,
}

/// One fish `fine` 1 for the net of a portrait, put into the river by `at`.
fn fish(
    tris: &mut Vec<Tri>,
    eye: &mut Vec<(Vec3, Vec3, f32)>,
    open: u8,
    fine: f32,
    swim: fn(Vec3) -> Vec3,
    at: impl Fn(Vec3) -> Vec3,
) {
    let from = tris.len();
    let many = |n: f32| (n * fine) as usize;
    if open > 0 {
        crate::salmon_inside::build(tris, open == 2);
    } else {
        for side in [1.0f32, -1.0] {
            let near = if side > 0.0 { 1.0 } else { 0.45 };
            let (nu, nv) = (many(2300.0 * near), many(1000.0 * near));
            let x = |u: f32| 1.023 * u.powf(1.35);
            let flank = |x: f32, a: f32| {
                let (p, colour) = salmon::flank(x, a, side);
                (swim(p), colour)
            };
            sheet(tris, SKIN, nu, nv, |u, v| {
                let (e, g) = (0.45 / nu as f32, 0.45 / nv as f32);
                let (p, colour) = flank(x(u), v);
                let du = flank(x((u + e).min(1.0)), v).0 - flank(x((u - e).max(0.0)), v).0;
                let dv = flank(x(u), (v + g).min(1.0)).0 - flank(x(u), (v - g).max(0.0)).0;
                let mut c = corner(p, du.cross(dv).normalize_or(Vec3::Z) * side, colour);
                c.uv = vec2(x(u), v);
                c
            });
            sheet(tris, GUM, 40, 20, |u, v| {
                corner(
                    swim(gape(u, v, side)),
                    Vec3::Z * side,
                    vec3(0.060, 0.017, 0.016),
                )
            });
        }
        sheet(tris, JAW, many(500.0), many(700.0), |u, v| {
            let e = 0.001;
            let f = |t: f32, u: f32| swim(jaw(t.clamp(0.0, 1.0), u).0);
            let (_, colour) = jaw(v, u);
            let n = (f(v, u + e) - f(v, u - e))
                .cross(f(v + e, u) - f(v - e, u))
                .normalize_or(Vec3::NEG_X);
            let mut c = corner(f(v, u), -n, colour);
            c.uv = vec2(v, u * 0.2);
            c
        });
        for (way, thick) in teeth() {
            tube(
                tris,
                TOOTH,
                &way.map(swim),
                |t| thick * (1.02 - t).powf(0.7),
                16,
                20,
            );
        }
    }
    fins(|i, side, f| {
        // The near breast fin would hide the organs.
        if open < 2 || side != Some(1.0) {
            fan(tris, i, f, fine, swim);
        }
    });
    for (k, p) in eyes().into_iter().enumerate() {
        let kind = EYE + eye.len() as u16;
        let p = swim(p);
        sheet(tris, kind, 64, 48, |u, v| {
            let ((s, c), (t, q)) = ((u * TAU).sin_cos(), (v * PI).sin_cos());
            let n = vec3(t * c, q, t * s);
            corner(p + n * BALL, n, Vec3::ZERO)
        });
        let look = vec3(-0.16, 0.02, if k == 0 { 1.0 } else { -1.0 }).normalize();
        let size = at(p + Vec3::X * BALL).distance(at(p));
        eye.push((at(p), (at(p + look) - at(p)).normalize(), size));
    }
    let zero = at(Vec3::ZERO);
    for t in &mut tris[from..] {
        for c in &mut t.c {
            c.p = at(c.p);
            c.n = (at(c.n) - zero).normalize_or(Vec3::Y);
        }
    }
}

fn fan(tris: &mut Vec<Tri>, i: usize, f: &Fan, fine: f32, swim: fn(Vec3) -> Vec3) {
    let at = |u: f32, v: f32| {
        let (p, ray) = f.at(u, v);
        let fat = if i == 1 { 0.0 } else { ray };
        (swim(p), fat)
    };
    sheet(
        tris,
        FIN,
        (f.nu as f32 * fine) as usize,
        (150.0 * fine) as usize,
        |u, v| {
            let e = 0.0012;
            let du = at((u + e).min(1.0), v).0 - at((u - e).max(0.0), v).0;
            let dv = at(u, (v + e).min(1.0)).0 - at(u, (v - e).max(0.0)).0;
            let (p, ray) = at(u, v);
            let mut c = corner(p, du.cross(dv).normalize_or(f.out), dye(i, u, v, ray));
            c.uv = vec2(if i == 1 { 1.0 } else { ray }, v);
            c
        },
    );
}

impl Salmon {
    /// `open` shows the first without its skin: 1 to the muscles, 2 with its
    /// left side opened to the organs.
    pub fn new(open: u8, rng: &mut Rng) -> Self {
        let (mut tris, mut eye) = (Vec::new(), Vec::new());
        fish(&mut tris, &mut eye, open, 1.0, swim, |p| p);
        // The others of the run, further off.
        for (place, yaw, size, bend) in [
            (vec3(0.62, 0.10, -1.35), 0.10f32, 0.92f32, 0),
            (vec3(-0.95, -0.03, -1.9), -0.06, 1.0, 1),
            (vec3(1.30, -0.06, -2.7), 0.05, 0.95, 1),
            (vec3(-0.10, 0.20, -3.3), -0.04, 0.9, 0),
        ] {
            let turn = Quat::from_rotation_y(yaw);
            let bend = if bend == 0 { other } else { swim };
            fish(&mut tris, &mut eye, 0, 0.22, bend, move |p| {
                place + turn * p * size
            });
        }
        bed(&mut tris, rng);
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
        let net = 0.74 + 0.58 * ripple(c.p) * smooth(-0.2, 0.7, c.n.y);
        Some(match kind {
            BONE..=SOFT => {
                let mm = Corner {
                    p: c.p * 500.0,
                    uv: vec2(c.uv.x, c.uv.y * 1000.0),
                    ..*c
                };
                let (colour, rough, gloss, n) = look(kind, &mm);
                Matter {
                    n,
                    ..plain(colour, rough, gloss)
                }
            }
            SKIN | JAW => {
                let grain = 1.0
                    + 0.10
                        * noise(vec2(c.uv.x, c.uv.y * 0.3) * 1500.0)
                        * smooth(0.003, 0.0005, fine);
                plain(
                    c.colour * net * grain,
                    0.42 + 0.08 * noise(c.uv * 60.0),
                    0.020,
                )
            }
            FIN => {
                let (ray, v) = (c.uv.x, c.uv.y);
                let thin = (0.30 + 0.38 * v) * (1.0 - 0.75 * ray);
                Matter {
                    through: c.colour * thin * 1.5 * net,
                    ..plain(c.colour * (1.0 - 0.40 * thin) * net, 0.38, 0.028)
                }
            }
            ROCK => plain(
                c.colour * (0.62 + 0.9 * ripple(c.p) * smooth(0.0, 0.8, c.n.y)),
                0.62,
                0.028,
            ),
            WEED => Matter {
                through: c.colour * 0.55,
                ..plain(c.colour * net, 0.45, 0.028)
            },
            TOOTH => plain(vec3(0.60, 0.56, 0.46), 0.25, 0.045),
            GUM => plain(c.colour, 0.35, 0.03),
            _ => {
                let (at, gaze, size) = self.eye[usize::from(kind - EYE)];
                let q = (c.p - at) / size;
                let e = gaze.cross(Vec3::Y).normalize();
                let flat = vec2(q.dot(e), q.dot(e.cross(gaze)));
                plain(iris(flat.length(), flat.y.atan2(flat.x)), 0.03, 0.035)
            }
        })
    }
}

/// Height of the gravel under the cobbles.
fn floor(p: Vec2) -> f32 {
    -0.47 + 0.07 * noise(p * 0.7 + 3.0) + 0.030 * noise(p * 1.9) + 0.10 * smooth(-1.5, -5.0, p.y)
}

/// The bed of the river: cobbles, worn round, of many rocks, in gravel.
fn bed(tris: &mut Vec<Tri>, rng: &mut Rng) {
    let far = |t: f32| (t * 2.0 - 1.0) * (1.1 + 4.2 * (t * 2.0 - 1.0).powi(2));
    let place = |u: f32, v: f32| vec2(0.5 + far(u), -1.6 + far(v));
    sheet(tris, ROCK, 500, 500, |u, v| {
        let p = place(u, v);
        let grit = noise(p * 90.0) + 0.6 * noise(p * 210.0);
        corner(
            vec3(p.x, floor(p) + 0.008 * grit, p.y),
            (Vec3::Y + 0.35 * vec3(noise(p * 90.0 + 5.0), 0.0, noise(p * 90.0 + 50.0))).normalize(),
            vec3(0.105, 0.092, 0.066) * (1.0 + 0.45 * grit),
        )
    });
    let kinds = [
        vec3(0.170, 0.165, 0.150),
        vec3(0.105, 0.110, 0.108),
        vec3(0.260, 0.205, 0.130),
        vec3(0.180, 0.105, 0.066),
        vec3(0.330, 0.305, 0.255),
        vec3(0.085, 0.098, 0.082),
        vec3(0.215, 0.140, 0.100),
    ];
    let mut stones: Vec<(Vec2, f32)> = Vec::new();
    for i in 0..9000 {
        // Large ones first, then small ones into the gaps.
        let size =
            0.155 * (1.0 - i as f32 / 9000.0).powf(1.6).max(0.10) * (0.75 + 0.5 * rng.next());
        let at = place(rng.next(), rng.next());
        if stones
            .iter()
            .any(|(p, s)| p.distance(at) < 0.80 * (s + size))
        {
            continue;
        }
        stones.push((at, size));
        let turn = Quat::from_rotation_y(rng.next() * TAU)
            * Quat::from_rotation_z(0.5 * (rng.next() - 0.5));
        let half = vec3(1.0, 0.50 + 0.25 * rng.next(), 0.68 + 0.25 * rng.next()) * size;
        let own = rng.next() * 900.0;
        let tint = kinds[(rng.next() * 6.99) as usize] * (0.75 + 0.5 * rng.next());
        let vein = rng.next() > 0.72;
        let middle = vec3(at.x, floor(at) + 0.30 * half.y, at.y);
        let n = if size > 0.05 { 64 } else { 26 };
        let shape = |d: Vec3| {
            let q = vec2(d.x + 0.7 * d.y, d.z - 0.6 * d.y) + own;
            let r = 1.0 + 0.13 * noise(q * 1.3) + 0.05 * noise(q * 3.1) + 0.010 * noise(q * 11.0);
            // Worn, but not quite a ball.
            let box_ = d.abs().max_element().powf(0.35);
            turn * (d * half * r / box_)
        };
        sheet(tris, ROCK, n, n / 2, |u, v| {
            let dir = |u: f32, v: f32| {
                let ((s, c), (t, q)) = ((u * TAU).sin_cos(), (v * PI).sin_cos());
                vec3(t * c, q, t * s)
            };
            let e = 0.01;
            let d = dir(u, v);
            let p = shape(d);
            let v_ = v.clamp(0.02, 0.98);
            let mut m = (shape(dir(u, v_ + e)) - shape(dir(u, v_ - e)))
                .cross(shape(dir(u + e, v_)) - shape(dir(u - e, v_)))
                .normalize_or(d);
            if m.dot(p) < 0.0 {
                m = -m;
            }
            let q = vec2(d.x + 0.4 * d.y, d.z + 0.3 * d.y) * 3.0 + own;
            let speck = 1.0 + 0.22 * noise(q * 3.0) + 0.25 * noise(q * 13.0);
            let band = smooth(
                0.06,
                0.02,
                (d.dot(vec3(0.6, 0.5, 0.62)) + 0.08 * noise(q)).abs(),
            );
            let mut colour = tint * speck;
            if vein {
                colour = colour.lerp(vec3(0.42, 0.40, 0.36), 0.8 * band);
            }
            // A film of brown algae where the light falls.
            let film = smooth(0.1, 0.8, m.y) * smooth(-0.3, 0.4, noise(q * 0.8 + 40.0));
            colour = colour.lerp(vec3(0.100, 0.088, 0.034), 0.5 * film);
            corner(middle + p, m, colour * smooth(-0.6, 0.5, d.y).max(0.25))
        });
    }
}
