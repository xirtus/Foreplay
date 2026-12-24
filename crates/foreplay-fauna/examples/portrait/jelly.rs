//! Moon jellies: clear bells one unit wide, drawn as layers that light goes
//! straight through. Measured from CC0 photographs of *Aurelia aurita*.

use super::trace::{Corner, Matter, Rng, Tri};
use super::{corner, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::moon_jelly::{
    self, Layer, Pulse, bell, canals, frill, glow, hairs, pouch, rib, ribbon,
};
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
const GAME: u16 = 10;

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
    canals(
        || rng.next(),
        |line, thick| {
            let line: Vec<Vec3> = (0..=24).map(|i| line(i as f32 / 24.0)).collect();
            tube(&mut tris, CANAL, &line, &|v| thick * (1.0 - 0.18 * v));
        },
    );
    let ring: Vec<Vec3> = (0..=720)
        .map(|i| bell(0.985, i as f32 / 720.0 * TAU, 0.93))
        .collect();
    tube(&mut tris, CANAL, &ring, &|_| 0.0014);
    for k in 0..4 {
        skin(&mut tris, ORGAN, 700, 16, &|u, v| ribbon(k, u, v));
        skin(&mut tris, POUCH, 60, 24, &|u, v| pouch(k, u, v));
        for side in [-1.0f32, 1.0] {
            skin(&mut tris, ARM, 26, 1600, &|u, v| frill(k, side, u, v));
        }
        let line: Vec<Vec3> = (0..=60).map(|i| rib(k, i as f32 / 60.0)).collect();
        tube(&mut tris, ARM, &line, &|v| {
            0.0060 * (1.0 - v).powf(0.7) + 0.0008
        });
    }
    hairs(
        || rng.next(),
        |_, line| {
            let line: Vec<Vec3> = (0..=22).map(|i| line(i as f32 / 22.0)).collect();
            tube(&mut tris, HAIR, &line, &|v| 0.000_85 * (1.0 - 0.6 * v));
        },
    );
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

fn layer(kind: u16) -> Layer {
    match kind {
        OUTER => Layer::Outer,
        INNER => Layer::Inner,
        CANAL => Layer::Canal,
        LIP => Layer::Lip,
        ORGAN => Layer::Organ,
        POUCH => Layer::Pouch,
        ARM => Layer::Arm,
        HAIR => Layer::Hair,
        _ => Layer::Speck,
    }
}

/// As a game has it: six moments of a beat, or one.
pub fn moments(one: bool) -> Vec<Tri> {
    let jelly = moon_jelly::grow();
    let mut tris = Vec::new();
    for i in 0..if one { 1 } else { 6 } {
        let mut way = Pulse::new(Vec3::ZERO, Quat::from_rotation_z(-0.35), 0.0);
        for _ in 0..if one { 150 } else { 126 + 21 * i } {
            way.step(1.0 / 60.0, vec3(0.6, 1.8, 0.4));
        }
        way.at = Vec3::ZERO;
        let posed = jelly.body.posed(&way.pose());
        let at = if one {
            Vec3::Y * -0.14
        } else {
            vec3((i % 3) as f32 - 1.0, 0.36 - (i / 3) as f32, 0.0) * 1.25
        };
        for t in jelly.body.indices.chunks_exact(3) {
            let c = [t[0], t[1], t[2]].map(|k| {
                let k = k as usize;
                Corner {
                    p: at + posed[k].0 / 0.24,
                    n: posed[k].1,
                    colour: jelly.body.vertices[k].colour,
                    uv: vec2(jelly.stop[k], 0.0),
                }
            });
            tris.push(Tri { c, kind: GAME });
        }
    }
    tris
}

/// `through`: what a layer lets by when seen straight on. `colour`: how it
/// glows in the light from above.
pub fn matter(kind: u16, c: &Corner) -> Option<Matter> {
    let (u, v) = (c.uv.x, c.uv.y);
    let (stop, glow) = if kind == GAME {
        (u, c.colour)
    } else {
        glow(layer(kind), u, v)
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
