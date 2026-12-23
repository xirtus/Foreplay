//! Moon jellies: clear bells one unit wide, drawn as layers that light goes
//! straight through. Measured from CC0 photographs of *Aurelia aurita*.

use super::trace::{Corner, Matter, Rng, Tri};
use super::{corner, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

const OUTER: u16 = 1;
const INNER: u16 = 2;
const CANAL: u16 = 3;
const ORGAN: u16 = 4;
const ARM: u16 = 5;
const HAIR: u16 = 6;
const POUCH: u16 = 7;
const SPECK: u16 = 8;
const LIP: u16 = 9;

fn hash(x: f32, y: f32) -> f32 {
    ((x * 127.1 + y * 311.7).sin() * 43_758.547).rem_euclid(1.0)
}

fn noise(p: Vec2) -> f32 {
    let (i, f) = (p.floor(), p - p.floor());
    let w = f * f * (3.0 - 2.0 * f);
    let at = |a: f32, b: f32| hash(i.x + a, i.y + b);
    let low = at(0.0, 0.0) + (at(1.0, 0.0) - at(0.0, 0.0)) * w.x;
    let high = at(0.0, 1.0) + (at(1.0, 1.0) - at(0.0, 1.0)) * w.x;
    2.0 * (low + (high - low) * w.y) - 1.0
}

/// A place on the bell: `s` from the crown to the rim, `a` round it, `deep`
/// from the outer face to the inner.
fn bell(s: f32, a: f32, deep: f32) -> Vec3 {
    let f = s * PI * 0.5;
    let (mut r, mut y) = (
        0.5 * f.sin().powf(0.94),
        0.315 * f.cos().max(0.0).powf(0.80),
    );
    // Thick at the crown, thin at the rim.
    let thick = 0.088 * (1.0 - s * s).powf(1.1) + 0.007;
    let out = vec2(f.sin(), f.cos() * 1.25).normalize();
    r -= out.x * thick * deep;
    y -= out.y * thick * deep;
    // The rim draws in, then flares.
    let rim = smooth(0.80, 1.0, s);
    r += 0.020 * rim * rim - 0.012 * smooth(0.70, 0.86, s) * (1.0 - rim);
    // Eight broad lobes with a small notch between.
    let notch = (a * 4.0).cos().abs().powi(60);
    y += 0.010 * notch * rim - 0.014 * rim * (1.0 - notch);
    r *= 1.0 - 0.014 * notch * rim;
    // It is soft: no two sides are the same.
    let way = Vec2::from_angle(a);
    r *= 1.0 + s * (0.020 * noise(way * 1.3 + 4.0) + 0.012 * rim * noise(way * 5.0));
    y += s.powi(3)
        * (0.026 * noise(way * 1.1 - 7.0)
            + 0.012 * (a * 16.0 + 2.0 * noise(way * 2.0)).sin() * rim);
    vec3(way.x * r, y, way.y * r)
}

/// A face over (u, v), with its own normals.
fn skin(tris: &mut Vec<Tri>, kind: u16, nu: usize, nv: usize, at: &dyn Fn(f32, f32) -> Vec3) {
    sheet(tris, kind, nu, nv, |u, v| {
        let e = 0.0015;
        let du = at(u + e, v) - at(u - e, v);
        let dv = at(u, (v + e).min(1.0)) - at(u, (v - e).max(0.0));
        let mut c = corner(at(u, v), dv.cross(du).normalize_or(Vec3::Y), Vec3::ZERO);
        c.uv = vec2(u, v);
        c
    });
}

/// A thin tube along a line of points, its thickness given along it.
fn tube(tris: &mut Vec<Tri>, kind: u16, line: &[Vec3], thick: &dyn Fn(f32) -> f32) {
    let last = line.len() - 1;
    sheet(tris, kind, 6, last, |u, v| {
        let i = (v * last as f32).round() as usize;
        let way = (line[(i + 1).min(last)] - line[i.saturating_sub(1)]).normalize_or(Vec3::Y);
        let side = way.any_orthonormal_vector();
        let (s, k) = (u * TAU).sin_cos();
        let n = side * k + way.cross(side) * s;
        let mut c = corner(line[i] + n * thick(v), n, Vec3::ZERO);
        c.uv = vec2(u, v);
        c
    });
}

/// Canals in the floor of the bell: straight ones, and ones that fork again
/// and again on their way to the ring at the rim.
fn canals(tris: &mut Vec<Tri>, rng: &mut Rng) {
    let on = |s: f32, a: f32| bell(s, a, 0.93);
    let mut run = |s0: f32, a0: f32, s1: f32, a1: f32, thick: f32| {
        let sway = (hash(a0, s1) - 0.5) * 0.05;
        let line: Vec<Vec3> = (0..=24)
            .map(|i| {
                let t = i as f32 / 24.0;
                let a = a0 + (a1 - a0) * smooth(0.0, 0.75, t) + sway * (t * PI).sin() * t;
                on(s0 + (s1 - s0) * t, a + 0.004 * (t * 19.0 + a0 * 7.0).sin())
            })
            .collect();
        tube(tris, CANAL, &line, &|v| thick * (1.0 - 0.18 * v));
    };
    for k in 0..8 {
        let a = k as f32 * PI / 4.0 + 0.10 * (rng.next() - 0.5);
        run(0.24, a, 0.985, a, 0.0015);
        // Between each two, one that forks.
        let mid = (k as f32 + 0.5) * PI / 4.0 + 0.08 * (rng.next() - 0.5);
        let mut tips = vec![(0.24f32, mid, 0.30f32)];
        for step in 0..4 {
            let mut next = Vec::new();
            for (s, a, wide) in tips {
                let end = (s + 0.13 + 0.09 * rng.next()).min(0.985);
                let thick = 0.0016 - 0.00022 * step as f32;
                if step > 0 && rng.next() < 0.22 {
                    run(s, a, end, a, thick);
                    next.push((end, a, wide));
                    continue;
                }
                for side in [-1.0, 1.0] {
                    let to = a + side * wide * 0.5 * (0.8 + 0.4 * rng.next());
                    run(s, a, end, to, thick);
                    next.push((end, to, wide * 0.52));
                }
            }
            tips = next;
        }
        for (s, a, _) in tips {
            run(s, a, 0.985, a, 0.0008);
        }
    }
    let ring: Vec<Vec3> = (0..=720)
        .map(|i| on(0.985, i as f32 / 720.0 * TAU))
        .collect();
    tube(tris, CANAL, &ring, &|_| 0.0014);
}

/// Four horseshoes, open towards the middle, each a pleated ribbon.
fn organs(tris: &mut Vec<Tri>) {
    for k in 0..4 {
        let a = (k as f32 + 0.5) * PI * 0.5 + 0.05 * (hash(k as f32, 1.0) - 0.5);
        let mid = Vec2::from_angle(a) * 0.132;
        let size = 0.068 * (0.94 + 0.12 * hash(k as f32, 2.0));
        let floor = |p: Vec2| {
            bell(
                (p.length() / 0.5).asin().max(0.0) / (PI * 0.5) * 1.02,
                p.y.atan2(p.x),
                1.0,
            )
            .y
        };
        let line = |t: f32| {
            // Round from one end to the other, the gap towards the middle.
            let b = a + PI + 0.62 + (TAU - 1.24) * t;
            let r = size
                * (1.0 + 0.06 * noise(vec2(t * 5.0, k as f32 * 3.0))
                    - 0.12 * ((t * 2.0 - 1.0).abs()).powi(6));
            mid + Vec2::from_angle(b) * r
        };
        skin(tris, ORGAN, 700, 16, &|u, v| {
            let u = u.clamp(0.0, 1.0);
            let p = line(u);
            let out = (p - mid).normalize();
            let pleat = (u * 190.0 + 9.0 * noise(vec2(u * 24.0, k as f32))).sin();
            let ends = smooth(0.0, 0.03, u) * smooth(1.0, 0.97, u);
            let hang = v * (0.019 + 0.006 * noise(vec2(u * 30.0, 9.0))) * ends;
            let q = p + out * (0.0055 * pleat * (0.35 + v) + 0.010 * (v - 0.5));
            vec3(q.x, floor(p) - 0.004 - hang, q.y)
        });
        // The pouch it lines.
        skin(tris, POUCH, 60, 24, &|u, v| {
            let p = mid + Vec2::from_angle(u * TAU) * size * 1.12 * (v * PI * 0.5).sin();
            vec3(p.x, floor(mid) - 0.004 - 0.030 * (v * PI * 0.5).cos(), p.y)
        });
    }
}

/// Four arms round the mouth: a rib with a wide frill on each side.
fn arms(tris: &mut Vec<Tri>) {
    for k in 0..4 {
        let a = k as f32 * PI * 0.5 + 0.12 * (hash(k as f32, 5.0) - 0.5);
        let (way, seed) = (Vec2::from_angle(a), k as f32 * 13.0);
        let rib = |v: f32| {
            let r = 0.012 + 0.27 * v.powf(0.85);
            let turn = 0.22 * noise(vec2(v * 1.8, seed)) * v;
            let p = Vec2::from_angle(turn).rotate(way) * r;
            let y = 0.175 - 0.055 * smooth(0.0, 0.10, v) - 0.13 * v - 0.23 * v * v;
            vec3(p.x, y + 0.02 * noise(vec2(v * 3.0, seed + 4.0)), p.y)
        };
        let across = vec3(-way.y, 0.0, way.x);
        for side in [-1.0f32, 1.0] {
            skin(tris, ARM, 26, 1600, &|u, v| {
                let u = u.clamp(0.0, 1.0);
                let wide =
                    (0.078 * (1.0 - v).powf(0.60) + 0.007) * (0.55 + 0.45 * smooth(0.0, 0.15, v));
                let swing = 0.55 + 0.35 * noise(vec2(v * 4.0, seed + side));
                let out = (across * side * swing.cos() + Vec3::NEG_Y * swing.sin()).normalize();
                let lift = out.cross(vec3(way.x, -0.6, way.y).normalize()) * side;
                // More rim than rib: it has to fold.
                let one = (v * 64.0 + seed + 5.0 * noise(vec2(v * 9.0, seed + side))).sin();
                let two = (v * 150.0 + seed * 2.0 + side + 5.0 * noise(vec2(v * 21.0, seed))).sin();
                rib(v)
                    + out * wide * u
                    + lift * (0.021 * one * u * u + 0.0075 * two * u * u) * (1.0 - 0.5 * v)
            });
        }
        let line: Vec<Vec3> = (0..=60).map(|i| rib(i as f32 / 60.0)).collect();
        tube(tris, ARM, &line, &|v| 0.0060 * (1.0 - v).powf(0.7) + 0.0008);
    }
}

/// One jelly: some 550 hairs hang from its rim.
fn one(rng: &mut Rng) -> Vec<Tri> {
    let mut tris = Vec::new();
    skin(&mut tris, OUTER, 512, 160, &|u, v| bell(v, u * TAU, 0.0));
    skin(&mut tris, INNER, 512, 160, &|u, v| bell(v, u * TAU, 1.0));
    // A rolled rim joins the two.
    let rim: Vec<Vec3> = (0..=900)
        .map(|i| bell(1.0, i as f32 / 900.0 * TAU, 0.5))
        .collect();
    tube(&mut tris, LIP, &rim, &|_| 0.0026);
    for k in 0..8 {
        // Where each lobe ends sits a small organ of balance and light.
        let p = bell(1.0, k as f32 * PI / 4.0, 0.5);
        ball(&mut tris, LIP, p, 0.0052);
    }
    canals(&mut tris, rng);
    organs(&mut tris);
    arms(&mut tris);
    for k in 0..560 {
        let a = (k as f32 + 0.6 * rng.next()) / 560.0 * TAU;
        let root = bell(0.998, a, 0.9);
        let way = Vec2::from_angle(a);
        let out = vec3(way.x, 0.0, way.y);
        let long = (0.085 + 0.085 * rng.next()) * (0.75 + 0.5 * noise(way * 3.0 + 2.0).abs());
        let (turn, tight) = (rng.next() * TAU, 5.0 + 6.0 * rng.next());
        let side = vec3(-way.y, 0.0, way.x);
        let drift = vec3(noise(way * 2.0), 0.0, noise(way * 2.0 + 9.0)) * 0.35;
        let line: Vec<Vec3> = (0..=22)
            .map(|i| {
                let t = i as f32 / 22.0;
                let curl = 0.010 * t * t;
                let (s, c) = (t * tight + turn).sin_cos();
                root + (Vec3::NEG_Y * t + (out * (0.35 - 0.55 * t) + drift * t) * t) * long
                    + (side * s + out * c) * curl
            })
            .collect();
        tube(&mut tris, HAIR, &line, &|v| 0.000_85 * (1.0 - 0.6 * v));
    }
    tris
}

fn ball(tris: &mut Vec<Tri>, kind: u16, at: Vec3, r: f32) {
    sheet(tris, kind, 12, 8, |u, v| {
        let ((s, c), (t, k)) = ((u * TAU).sin_cos(), (v * PI).sin_cos());
        let n = vec3(t * c, k, t * s);
        corner(at + n * r, n, Vec3::ZERO)
    });
}

/// One near, others far behind, and what drifts in the water.
pub fn bloom(rng: &mut Rng) -> Vec<Tri> {
    let first = one(rng);
    let mut tris = Vec::new();
    for (at, tilt, spin, size) in [
        (vec3(0.0, 0.02, 0.0), vec2(0.66, -0.42), 0.35, 1.0),
        (vec3(-1.25, 0.95, -3.0), vec2(-0.25, 0.5), 1.9, 0.92),
        (vec3(0.95, -0.42, -2.1), vec2(0.45, 0.35), 4.0, 0.60),
        (vec3(0.80, 1.00, -5.6), vec2(0.1, -0.6), 2.9, 1.0),
        (vec3(-0.90, -0.62, -4.4), vec2(0.7, 0.2), 0.9, 0.8),
    ] {
        let turn = Quat::from_rotation_x(tilt.x)
            * Quat::from_rotation_z(tilt.y)
            * Quat::from_rotation_y(spin);
        tris.extend(first.iter().map(|t| {
            let mut t = *t;
            for c in &mut t.c {
                c.p = at + turn * (c.p * size);
                c.n = turn * c.n;
            }
            t
        }));
    }
    for _ in 0..900 {
        let p = vec3(rng.next() - 0.5, rng.next() - 0.5, rng.next()) * vec3(3.4, 2.6, -7.0)
            + Vec3::Z * 3.0;
        ball(&mut tris, SPECK, p, 0.0010 + 0.0028 * rng.next().powi(4));
    }
    tris
}

/// `through`: what a layer lets by when seen straight on. `colour`: how it
/// glows in the light from above.
pub fn matter(kind: u16, c: &Corner) -> Option<Matter> {
    let (u, v) = (c.uv.x, c.uv.y);
    let white = vec3(0.80, 0.93, 1.0);
    let way = Vec2::from_angle(u * TAU) * v;
    let (stop, glow) = match kind {
        OUTER => {
            // Fine grains of sting cells, and the clear jelly under them.
            let grain = smooth(0.35, 0.75, noise(way * 150.0)) * 0.020;
            let rim = smooth(0.80, 1.0, v);
            (0.022 + grain + 0.035 * rim, white * 0.62)
        }
        INNER => {
            // Muscle runs round near the rim, and outward further in.
            let round = 0.5 + 0.5 * (v * 420.0 + 2.0 * noise(way * 9.0)).sin();
            let outward = 0.5 + 0.5 * (u * TAU * 150.0 + 2.0 * noise(way * 14.0)).sin();
            let k = smooth(0.45, 0.80, v);
            let cloud = 0.5 + 0.5 * noise(way * 5.0);
            (
                0.016 + 0.014 * (outward * (1.0 - k) + round * k) + 0.016 * cloud,
                white * 0.60,
            )
        }
        CANAL => (
            0.055 + 0.05 * hash((u * 3.0).floor(), 2.0) * 0.5,
            white * 0.85,
        ),
        LIP => (0.17, white * 0.95),
        ORGAN => (0.17 + 0.16 * v, vec3(0.92, 0.42, 0.72) * (0.72 + 0.28 * v)),
        POUCH => (0.030, vec3(0.80, 0.72, 0.92) * 0.6),
        ARM => {
            let edge = smooth(0.72, 1.0, u);
            let grain = 0.5 + 0.5 * noise(vec2(u * 9.0, v * 120.0));
            (
                0.075 * (1.0 - 0.45 * v) * (0.5 + grain) + 0.075 * edge,
                white * 0.85,
            )
        }
        HAIR => (0.24 * (1.0 - 0.7 * v), white * 0.75),
        _ => (0.45, white * 0.55),
    };
    // Light falls from above and fades on its way down.
    let light = 0.70 + 0.85 * smooth(-0.45, 0.40, c.p.y);
    let light = light * (0.80 + 0.35 * smooth(0.2, 0.9, c.n.dot(vec3(-0.5, 0.8, 0.3)).abs()));
    Some(Matter {
        colour: glow * light,
        through: Vec3::splat(1.0 - stop),
        rough: 1.0,
        gloss: 0.0,
        n: c.n,
        film: Vec2::ZERO,
    })
}
