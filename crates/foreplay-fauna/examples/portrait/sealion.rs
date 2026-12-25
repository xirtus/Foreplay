//! The rocky coast where seals and sea lions haul out: barnacled stone, and the
//! sea behind it.

use crate::trace::{Rng, Tri};
use crate::{corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::shape::noise;
use std::f32::consts::{PI, TAU};

const ROCK: u16 = 3;
pub const SEA: u16 = 4;
pub const SHELL: u16 = 8;

/// The rock, without its grain.
pub fn bed(p: Vec2) -> f32 {
    0.072 * smooth(0.10, -0.24, p.x) + 0.30 * smooth(-0.80, -1.7, p.x)
        - 0.10 * smooth(0.45, 1.05, p.x)
        - 1.7
            * smooth(
                0.85,
                1.75,
                p.x + 0.25 * noise(vec3(p.x * 1.6, 3.0, p.y * 1.6)),
            )
        - 1.9
            * smooth(
                0.55,
                1.55,
                -p.y + 0.30 * noise(vec3(p.x * 1.5, 8.0, p.y * 1.5)),
            )
        - 0.10 * smooth(0.40, 1.1, p.y)
        + 0.020 * noise(vec3(p.x * 3.4, 1.0, p.y * 3.4))
}

fn stone(p: Vec2) -> f32 {
    let v = |k: f32, o: f32| noise(vec3(p.x * k, o, p.y * k));
    let pits = v(26.0, 4.0).max(-0.2) + 0.55 * v(57.0, 6.0);
    let crack = smooth(
        0.07,
        0.0,
        (v(4.6, 11.0) + 0.35 * v(11.0, 12.0)).abs() * (1.0 + 0.3 * v(30.0, 13.0)),
    );
    bed(p) + 0.018 * v(9.0, 2.0) + 0.0095 * pits + 0.0034 * v(130.0, 7.0) + 0.0014 * v(310.0, 9.0)
        - 0.030 * crack
}

/// Swell and chop.
fn wave(p: Vec2) -> f32 {
    let mut y = 0.0;
    for (i, (way, long, high)) in [
        (1.35f32, 5.2f32, 0.120f32),
        (1.80, 2.9, 0.070),
        (0.70, 1.7, 0.040),
        (2.30, 0.93, 0.022),
        (1.10, 0.52, 0.012),
        (2.90, 0.31, 0.007),
        (0.20, 0.19, 0.004),
    ]
    .into_iter()
    .enumerate()
    {
        let d = p.dot(Vec2::from_angle(way));
        let drift = 2.2 * noise(vec3(p.x / long * 0.45, i as f32 * 9.0, p.y / long * 0.45));
        let s = (d * TAU / long + drift).sin();
        y += high * (1.0 - s.abs().powf(0.8)) * 1.2;
    }
    y
}

const TIDE: f32 = -1.15;

/// Rock, barnacles and the sea behind.
pub fn coast(tris: &mut Vec<Tri>, eye: Vec3, rng: &mut Rng) {
    let normal = |f: &dyn Fn(Vec2) -> f32, p: Vec2, e: f32| {
        vec3(
            f(p - Vec2::X * e) - f(p + Vec2::X * e),
            2.0 * e,
            f(p - Vec2::Y * e) - f(p + Vec2::Y * e),
        )
        .normalize()
    };
    sheet(tris, ROCK, 1700, 1500, |u, v| {
        let p = vec2(-2.3 + 4.6 * u, -1.9 + 3.6 * v);
        let y = stone(p);
        let k = |s: f32, o: f32| noise(vec3(p.x * s, o, p.y * s));
        // Brown stone, olive weed in the hollows, pale crusts on top.
        let mut c = vec3(0.150, 0.118, 0.082) * (1.0 + 0.35 * k(5.0, 1.0));
        let weed = smooth(
            -0.15,
            0.45,
            k(3.1, 21.0) + 0.6 * k(12.0, 22.0) - (y - bed(p)) * 26.0,
        );
        c = c.lerp(vec3(0.050, 0.056, 0.018), 0.85 * weed);
        let crust = smooth(0.30, 0.75, k(17.0, 31.0) + (y - bed(p)) * 20.0);
        c = c.lerp(vec3(0.36, 0.32, 0.25), 0.7 * crust);
        let wet = smooth(-0.2, 0.4, k(2.2, 41.0) + weed * 0.4);
        let mut out = corner(
            vec3(p.x, y, p.y),
            normal(&stone, p, 0.0022),
            c * (1.0 - 0.45 * wet),
        );
        out.uv = vec2(wet, 0.0);
        out
    });
    for _ in 0..9000 {
        let p = vec2(-1.9 + 3.6 * rng.next(), -0.9 + 2.2 * rng.next());
        if noise(vec3(p.x * 2.6, 51.0, p.y * 2.6)) + 0.5 * noise(vec3(p.x * 9.0, 52.0, p.y * 9.0))
            < 0.10
        {
            continue;
        }
        let r = 0.0035 + 0.0085 * rng.next() * rng.next();
        let base = vec3(p.x, stone(p) - 0.0015, p.y);
        let up = normal(&bed, p, 0.02);
        let side = up.cross(Vec3::X).normalize();
        let fore = side.cross(up);
        let (turn, tint) = (rng.next() * TAU, 0.75 + 0.4 * rng.next());
        sheet(tris, SHELL, 18, 5, |u, v| {
            let a = u * TAU;
            let rib = 1.0 + 0.10 * (a * 6.0 + turn).sin();
            // Outside, over the rim, and down into the dark mouth.
            let (wide, high, dark) = [
                (1.0, 0.0, 1.0),
                (0.78, 0.55, 1.0),
                (0.50, 1.0, 1.1),
                (0.38, 0.92, 0.5),
                (0.20, 0.45, 0.08),
                (0.0, 0.40, 0.04),
            ][(v * 5.0).round() as usize];
            let d = fore * a.cos() + side * a.sin();
            corner(
                base + d * r * wide * rib + up * r * 1.05 * high,
                (d + up * 0.6).normalize(),
                vec3(0.50, 0.46, 0.40) * tint * dark,
            )
        });
    }
    sea(tris, eye);
}

/// Rings of water widening from under the eye to the horizon.
pub fn sea(tris: &mut Vec<Tri>, eye: Vec3) {
    let normal = |f: &dyn Fn(Vec2) -> f32, p: Vec2, e: f32| {
        vec3(
            f(p - Vec2::X * e) - f(p + Vec2::X * e),
            2.0 * e,
            f(p - Vec2::Y * e) - f(p + Vec2::Y * e),
        )
        .normalize()
    };
    sheet(tris, SEA, 1500, 1500, |u, v| {
        let r = 0.8 * (420.0f32 / 0.8).powf(v);
        let a = -PI * (0.02 + 0.96 * u);
        let p = vec2(eye.x + r * a.cos(), eye.z + r * a.sin());
        let calm = smooth(160.0, 25.0, r);
        let e = (r * 0.004).max(0.01);
        let y = wave(p) * (0.25 + 0.75 * calm);
        let mut n = normal(&wave, p, e);
        n = Vec3::Y.lerp(n, 0.35 + 0.65 * calm).normalize();
        let k = |s: f32, o: f32| noise(vec3(p.x * s, o, p.y * s));
        // Foam in torn nets, thickest against the rock.
        let net = 1.0 - (k(1.6, 3.0) + 0.5 * k(4.1, 4.0) + 0.25 * k(9.0, 5.0)).abs() * 3.0;
        let shore = smooth(3.6, 0.9, vec2(p.x * 0.8, p.y + 0.2).length());
        let foam = smooth(0.25, 0.9, net + 0.9 * shore - 0.75 + 0.6 * k(0.35, 6.0));
        let deep = vec3(0.004, 0.090, 0.120).lerp(vec3(0.030, 0.235, 0.245), {
            smooth(-0.10, 0.28, y + 0.12 * k(0.25, 7.0))
        });
        let mut c = corner(vec3(p.x, TIDE + y, p.y), n, deep);
        c.uv = vec2(foam * calm, 0.0);
        c
    });
}
