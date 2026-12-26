//! A farmyard for fowl: trodden earth with crumbs, small stones and bits of
//! straw, and hedges behind it, out of focus.

use crate::macaw::noise;
use crate::trace::{Matter, Rng, Tri};
use crate::{corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};

/// Height of the earth, in millimetres, and how much of a stone lies there.
fn soil(q: Vec2) -> (f32, f32) {
    let wide = 13.0 * noise(q * 0.0035) + 5.0 * noise(q * 0.011 + 3.0);
    let clod = 2.2 * noise(q * 0.045) + 1.1 * noise(q * 0.13 + 7.0) + 0.45 * noise(q * 0.41);
    // Small stones, half sunk.
    let cell = (q / 34.0).floor();
    let mut stone = 0.0f32;
    for i in -1..=1 {
        for j in -1..=1 {
            let c = cell + vec2(i as f32, j as f32);
            let own = |k: f32| 0.5 + 0.5 * noise(c * 7.31 + k * 3.7);
            if own(1.0) < 0.55 {
                continue;
            }
            let at = (c + vec2(own(2.0), own(3.0))) * 34.0;
            let r = 2.0 + 6.0 * own(4.0) * own(5.0);
            let d = (q - at) * vec2(1.0, 0.75 + 0.5 * own(6.0));
            stone = stone.max((1.0 - d.length_squared() / (r * r)).max(0.0).sqrt() * r * 0.6);
        }
    }
    (wide + clod + stone, smooth(0.2, 1.0, stone))
}

pub fn land(
    tris: &mut Vec<Tri>,
    [earth, straw]: [u16; 2],
    at: Vec3,
    far: f32,
) -> impl Fn(Vec3) -> f32 + use<> {
    let base = vec2(0.0, 0.0);
    let here = soil(vec2(at.x, at.z) + base).0;
    // Flat where it stands, or its toes would hang in the air.
    let high = move |p: Vec3| {
        let q = vec2(p.x, p.z);
        let near = smooth(190.0, 60.0, q.distance(vec2(at.x, at.z)));
        at.y + (soil(q).0 - here) * (1.0 - 0.72 * near)
    };
    let place = move |u: f32, v: f32| {
        let (s, c) = (u * std::f32::consts::TAU).sin_cos();
        let p = at + vec3(c, 0.0, s) * (v * v * far);
        p.with_y(high(p))
    };
    sheet(tris, earth, 1500, 1100, |u, v| {
        let p = place(u, v);
        let e = 0.6 + 0.0016 * p.distance(at);
        let up = |d: Vec3| (high(p + d * e) - high(p - d * e)) / (2.0 * e);
        corner(
            p,
            vec3(-up(Vec3::X), 1.0, -up(Vec3::Z)).normalize(),
            Vec3::ZERO,
        )
    });
    let mut r = Rng(77);
    for i in 0..5200 {
        let a = r.next() * std::f32::consts::TAU;
        let d = 1900.0 * r.next().sqrt();
        let mid = at + vec3(a.cos(), 0.0, a.sin()) * d;
        // It lies in drifts.
        if noise(vec2(mid.x, mid.z) * 0.006) + 0.5 * r.next() < 0.05 {
            continue;
        }
        let long = 14.0 + 85.0 * r.next().powi(2);
        let turn = r.next() * std::f32::consts::TAU;
        let way = vec3(turn.cos(), 0.0, turn.sin());
        let wide = 0.7 + 1.3 * r.next();
        let bend = (r.next() - 0.5) * 0.5;
        let tone = 0.6 + 0.6 * r.next();
        let green = r.next() > 0.88;
        let colour = if green {
            vec3(0.12, 0.17, 0.035)
        } else {
            vec3(0.46, 0.34, 0.165)
        } * tone;
        let lift = 1.0 + 5.0 * r.next() * f32::from(u8::from(i % 3 == 0));
        let side = way.cross(Vec3::Y);
        let line: Vec<Vec3> = (0..=6)
            .map(|k| {
                let t = k as f32 / 6.0 - 0.5;
                let p = mid + way * long * t + side * bend * long * t * t;
                p.with_y(high(p) + 0.8 * wide + lift * (0.5 + t))
            })
            .collect();
        for k in 0..6 {
            let at = |k: usize, x: f32| {
                let n = (Vec3::Y + side * x * 0.8).normalize();
                corner(
                    line[k] + side * x * wide - Vec3::Y * x * x * 0.5 * wide,
                    n,
                    colour,
                )
            };
            for (a, b) in [(-1.0, 0.0), (0.0, 1.0)] {
                for c in [
                    [at(k, a), at(k, b), at(k + 1, a)],
                    [at(k, b), at(k + 1, b), at(k + 1, a)],
                ] {
                    tris.push(Tri { c, kind: straw });
                }
            }
        }
    }
    high
}

/// Earth as it looks at `p`.
pub fn look(p: Vec3, n: Vec3) -> Matter {
    let q = vec2(p.x, p.z);
    let (_, stone) = soil(q);
    let damp = noise(q * 0.004 + 9.0) + 0.5 * noise(q * 0.02);
    let fine = noise(q * 0.7) + 0.7 * noise(q * 1.9 + 4.0);
    let c = vec3(0.150, 0.100, 0.064).lerp(vec3(0.255, 0.185, 0.125), smooth(-0.7, 0.9, damp));
    let c = c.lerp(vec3(0.30, 0.275, 0.245), 0.8 * stone);
    // Grass takes over farther off.
    let far = smooth(700.0, 2300.0, q.length() + 420.0 * noise(q * 0.003 + 20.0));
    let c = c.lerp(vec3(0.105, 0.150, 0.040), 0.85 * far);
    Matter {
        colour: c * (1.0 + 0.20 * fine),
        through: Vec3::ZERO,
        rough: 0.9,
        gloss: 0.010,
        n: (n + vec3(noise(q * 1.3), 0.0, noise(q * 1.3 + 9.0)) * 0.22).normalize(),
        film: Vec2::ZERO,
    }
}

/// Hedges and light between them, out of focus.
pub fn behind(d: Vec3) -> Vec3 {
    let a = d.x.atan2(d.z);
    let el = d.y / vec2(d.x, d.z).length().max(1.0e-3);
    let p = vec2(a * 5.0, el * 6.0);
    let mass = noise(p) + 0.5 * noise(p * 2.3 + 5.0) + 0.22 * noise(p * 5.1);
    let deep = vec3(0.030, 0.052, 0.018).lerp(vec3(0.150, 0.215, 0.065), smooth(-0.8, 1.0, mass));
    let gold = smooth(0.35, 1.3, noise(p * 1.4 + 31.0) + 0.5 * mass);
    let hedge = deep.lerp(vec3(0.42, 0.45, 0.20), 0.5 * gold);
    let lawn = vec3(0.135, 0.180, 0.050) * (1.0 + 0.16 * noise(vec2(a * 14.0, el * 60.0)));
    lawn.lerp(
        hedge,
        smooth(-0.035, 0.03, el + 0.012 * noise(vec2(a * 9.0, 2.0))),
    )
}
