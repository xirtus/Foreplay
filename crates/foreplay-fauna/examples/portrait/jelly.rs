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
const EGG: u16 = 11;
const MUSCLE: u16 = 12;
const SLICE: u16 = 13;
const NERVE: u16 = 14;
const EYESPOT: u16 = 15;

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

/// Which way it is cut open, and how wide.
const CUT: (f32, f32) = (1.75, 0.62);

/// Whether a place round it is still there when it is opened.
fn kept(open: bool, a: f32) -> bool {
    let off = (a - CUT.0 + PI).rem_euclid(TAU) - PI;
    !open || off.abs() > CUT.1
}

/// One jelly, whole or with a wedge cut out of its bell.
fn one(open: bool, rng: &mut Rng) -> Vec<Tri> {
    let mut tris = Vec::new();
    let round = move |u: f32| {
        if open {
            CUT.0 + CUT.1 + u * (TAU - 2.0 * CUT.1)
        } else {
            u * TAU
        }
    };
    let faces = |tris: &mut Vec<Tri>, kind: u16, deep: f32| {
        sheet(tris, kind, 900, 260, |u, v| {
            let at = |a: f32, s: f32| bell(s, a, deep);
            let (e, a) = (0.002, round(u));
            let du = at(a + e, v) - at(a - e, v);
            let dv = at(a, (v + e).min(1.0)) - at(a, (v - e).max(0.0));
            let mut c = corner(at(a, v), dv.cross(du).normalize_or(Vec3::Y), Vec3::ZERO);
            c.uv = vec2((a / TAU).rem_euclid(1.0), v);
            c
        });
    };
    faces(&mut tris, OUTER, 0.0);
    faces(&mut tris, INNER, 1.0);
    if open {
        faces(&mut tris, MUSCLE, 1.02);
        for a in [CUT.0 - CUT.1, CUT.0 + CUT.1] {
            // The cut goes through clear jelly between two thin skins.
            skin(&mut tris, SLICE, 40, 260, &|u, v| bell(v, a, u));
            for deep in [0.0f32, 1.0] {
                let line: Vec<Vec3> = (0..=160).map(|i| bell(i as f32 / 160.0, a, deep)).collect();
                tube(&mut tris, LIP, &line, &|_| 0.0016);
            }
        }
        nerves(&mut tris, rng);
    }
    // A rolled rim joins the two, beaded with the roots of its tentacles.
    let rim: Vec<Vec3> = (0..=1400)
        .map(|i| bell(1.0, round(i as f32 / 1400.0), 0.5))
        .collect();
    tube(&mut tris, LIP, &rim, &|_| 0.0030);
    for k in 0..8 {
        // In each notch sits a small organ of balance and light.
        let a = k as f32 * PI / 4.0;
        if !kept(open, a) {
            continue;
        }
        let (p, q) = (bell(0.985, a, 0.5), bell(1.0, a, 0.5));
        let out = (q - p).normalize_or(Vec3::NEG_Y);
        ball(&mut tris, LIP, q, 0.0062);
        ball(
            &mut tris,
            if open { EYESPOT } else { LIP },
            q + out * 0.0055,
            0.0036,
        );
        for s in [-1.0f32, 1.0] {
            let side = vec3(-a.sin(), 0.0, a.cos()) * s;
            let line: Vec<Vec3> = (0..=8)
                .map(|i| {
                    let t = i as f32 / 8.0;
                    q + side * 0.010 * (t * PI).sin().max(0.2) + out * 0.020 * t
                })
                .collect();
            tube(&mut tris, LIP, &line, &|v| 0.0030 * (1.0 - v * v).max(0.05));
        }
    }
    canals(
        || rng.next(),
        |line, thick| {
            let line: Vec<Vec3> = (0..=24).map(|i| line(i as f32 / 24.0)).collect();
            let mid = line[12];
            if kept(open, mid.z.atan2(mid.x)) {
                tube(&mut tris, CANAL, &line, &|v| thick * (1.0 - 0.18 * v));
            }
        },
    );
    let ring: Vec<Vec3> = (0..=1000)
        .map(|i| bell(0.978, round(i as f32 / 1000.0), 0.93))
        .collect();
    tube(&mut tris, CANAL, &ring, &|_| 0.0017);
    for k in 0..4 {
        skin(&mut tris, ORGAN, 1100, 22, &|u, v| ribbon(k, u, v));
        skin(&mut tris, POUCH, 60, 24, &|u, v| pouch(k, u, v));
        filaments(&mut tris, k, rng);
        for side in [-1.0f32, 1.0] {
            skin(&mut tris, ARM, 40, 2200, &|u, v| frill(k, side, u, v));
            // Short fingers and carried eggs all along its hem.
            for _ in 0..520 {
                let v = 0.02 + 0.80 * rng.next().powf(1.35);
                let u = 1.0 - 0.45 * rng.next().powi(3);
                let p = frill(k, side, u, v);
                let j = vec3(rng.next(), rng.next(), rng.next()) - 0.5;
                ball(&mut tris, EGG, p + j * 0.003, 0.0006 + 0.0010 * rng.next());
            }
        }
        let line: Vec<Vec3> = (0..=60).map(|i| rib(k, i as f32 / 60.0)).collect();
        tube(&mut tris, ARM, &line, &|v| {
            0.0070 * (1.0 - v).powf(0.7) + 0.0008
        });
    }
    hairs(
        1100,
        || rng.next(),
        |a, line| {
            if kept(open, a) {
                let line: Vec<Vec3> = (0..=44).map(|i| line(i as f32 / 44.0)).collect();
                tube(&mut tris, HAIR, &line, &|v| 0.000_80 * (1.0 - 0.55 * v));
                ball(&mut tris, LIP, line[0], 0.0024);
            }
        },
    );
    tris
}

/// Threads in the stomach, inside each horseshoe, that kill and digest.
fn filaments(tris: &mut Vec<Tri>, k: usize, rng: &mut Rng) {
    for i in 0..90 {
        let u = 0.04 + 0.92 * (i as f32 + rng.next()) / 90.0;
        let (p, q) = (ribbon(k, u, 0.2), pouch(k, 0.0, 0.0));
        let to = vec3(q.x - p.x, 0.0, q.z - p.z);
        let (a, b) = (rng.next() * TAU, 0.20 + 0.22 * rng.next());
        let line: Vec<Vec3> = (0..=10)
            .map(|i| {
                let t = i as f32 / 10.0;
                p + to * b * t
                    + vec3(
                        0.003 * (a + t * 5.0).sin(),
                        -0.006 * t,
                        0.003 * (a + t * 4.0).cos(),
                    ) * t
            })
            .collect();
        tube(tris, ORGAN, &line, &|v| 0.0006 * (1.0 - 0.6 * v));
    }
}

/// Its nerves are a net without a brain, thickest round the eight organs at
/// its rim.
fn nerves(tris: &mut Vec<Tri>, rng: &mut Rng) {
    let on = |s: f32, a: f32| bell(s, a, 1.045);
    for k in 0..8 {
        let a = k as f32 * PI / 4.0;
        for _ in 0..34 {
            let (to_s, to_a) = (0.30 + 0.60 * rng.next(), a + (rng.next() - 0.5) * 1.15);
            let sway = (rng.next() - 0.5) * 0.12;
            let line: Vec<Vec3> = (0..=20)
                .map(|i| {
                    let t = i as f32 / 20.0;
                    on(
                        0.985 + (to_s - 0.985) * t,
                        a + (to_a - a) * t + sway * (t * PI).sin(),
                    )
                })
                .collect();
            let m = line[10];
            if kept(true, m.z.atan2(m.x)) && kept(true, a) {
                tube(tris, NERVE, &line, &|v| 0.0011 * (1.0 - 0.65 * v));
            }
        }
    }
    for _ in 0..520 {
        let (s, a) = (0.28 + 0.66 * rng.next().sqrt(), rng.next() * TAU);
        let (ds, da) = ((rng.next() - 0.5) * 0.14, (rng.next() - 0.5) * 0.30);
        if kept(true, a) && kept(true, a + da) {
            let line: Vec<Vec3> = (0..=6)
                .map(|i| {
                    let t = i as f32 / 6.0;
                    on(s + ds * t, a + da * t)
                })
                .collect();
            tube(tris, NERVE, &line, &|_| 0.0005);
            ball(tris, NERVE, line[0], 0.0014);
        }
    }
}

fn ball(tris: &mut Vec<Tri>, kind: u16, at: Vec3, r: f32) {
    sheet(tris, kind, 12, 8, |u, v| {
        let ((s, c), (t, k)) = ((u * TAU).sin_cos(), (v * PI).sin_cos());
        let n = vec3(t * c, k, t * s);
        corner(at + n * r, n, Vec3::ZERO)
    });
}

/// One near, others far behind, and what drifts in the water.
pub fn bloom(open: bool, rng: &mut Rng) -> Vec<Tri> {
    let first = one(open, rng);
    let mut tris = Vec::new();
    let others = if open { 1 } else { 5 };
    for (at, tilt, spin, size) in [
        (vec3(0.0, 0.02, 0.0), vec2(0.66, -0.42), 0.35, 1.0),
        (vec3(-1.25, 0.95, -3.0), vec2(-0.25, 0.5), 1.9, 0.92),
        (vec3(0.95, -0.42, -2.1), vec2(0.45, 0.35), 4.0, 0.60),
        (vec3(0.80, 1.00, -5.6), vec2(0.1, -0.6), 2.9, 1.0),
        (vec3(-0.90, -0.62, -4.4), vec2(0.7, 0.2), 0.9, 0.8),
    ]
    .into_iter()
    .take(others)
    {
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
    let way = Vec2::from_angle(u * TAU) * v;
    let (stop, glow) = match kind {
        GAME => (u, c.colour),
        EGG => (0.34, vec3(1.0, 0.92, 0.76) * 0.80),
        MUSCLE => {
            // A broad band of ring muscle by the rim, fine rays further in.
            let ring = 0.5 + 0.5 * (v * 520.0 + 3.0 * moon_jelly::noise(way * 9.0)).sin();
            let ray = 0.5 + 0.5 * (u * TAU * 210.0 + 2.0 * moon_jelly::noise(way * 14.0)).sin();
            let k = smooth(0.50, 0.62, v) * smooth(0.985, 0.95, v);
            let there = smooth(0.26, 0.34, v);
            (
                there * (0.16 + 0.44 * ring * k + 0.30 * ray * (1.0 - k)),
                vec3(0.62, 0.085, 0.060),
            )
        }
        SLICE => (0.16, vec3(0.25, 0.62, 1.0) * 0.60),
        NERVE => (0.75, vec3(0.95, 0.62, 0.10)),
        EYESPOT => (0.92, vec3(0.42, 0.10, 0.06)),
        _ => glow(layer(kind), u, v),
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
        // The bell is a lens of clear jelly between its two skins.
        film: match kind {
            OUTER => vec2(0.36, 260.0),
            INNER => vec2(0.36, 90.0),
            _ => Vec2::ZERO,
        },
    })
}
