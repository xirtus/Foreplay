// SPDX-License-Identifier: MPL-2.0
//! The holy night. The composition is our own.

use crate::beasts::{donkey, lamb, melted, ox};
use crate::cast::{Part, play, stuff};
use crate::figure::{Hand, Stance};
use crate::hair::Cut;
use crate::props::{beam, disc, grass, noise, rough, sheet, town, tube, with};
use crate::stage::Thing;
use crate::stations::rack::*;
use crate::stations::{Scene, man, measure, sky, soil, woman};
use crate::wardrobe::{mantle, tunic};
use crate::way::{Spot, cast, kneeling, made, mary, path, standing, take};
use bevy_math::{Mat3, Quat, Vec3, vec2, vec3};
use foreplay_people::{FaceMuscles, Person, PersonRecipe};
use foreplay_persona::people_bridge::persona_person;
use std::f32::consts::TAU;

fn step(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hump(p: Vec3, at: Vec3, r: Vec3) -> f32 {
    (-((p - at) / r).length_squared()).exp()
}

/// Turns a grown head into that of a newborn. Heads grow by a strain that is the same all round
/// but for the angle to the crown (Todd, Mark, Shaw and Pittenger, 1980); taken backwards, the
/// skull swells and the jaw draws in. What is left of the grown face is then softened. `p` is
/// measured from between the ears, metres, crown up, face to z.
fn younger(p: Vec3) -> Vec3 {
    let r = p.length().max(1e-4);
    let up = vec3(0.0, 0.94, -0.34);
    let mut q = p * (1.0 + 0.30 * p.dot(up) / r);
    let m = |x: f32, y: f32, z: f32| {
        let k = vec3(x, y, z);
        let l = k.length();
        k * (1.0 + 0.30 * k.dot(up) / l)
    };
    // the nose: short, low, a button
    let nose = m(0.0, -0.036, 0.118);
    let w = hump(q, nose, vec3(0.022, 0.034, 0.045));
    q.z -= w * 0.020;
    q.y += 0.006 * w;
    // full cheeks, no cheekbones; round chin close under the mouth
    for s in [1.0f32, -1.0] {
        let c = m(0.046 * s, -0.056, 0.070);
        let w = hump(q, c, vec3(0.030, 0.030, 0.045));
        q += vec3(0.011 * s, 0.0, 0.011) * w;
        // the corners of the mouth turn up in sleep
        let w = hump(q, m(0.026 * s, -0.077, 0.098), vec3(0.016, 0.014, 0.04));
        q += vec3(-0.006 * s, 0.0105, 0.0) * w;
    }
    // small full lips
    q.z += 0.005 * hump(q, m(0.0, -0.078, 0.112), vec3(0.018, 0.013, 0.03));
    let chin = m(0.0, -0.100, 0.085);
    q += vec3(0.0, 0.010, -0.006) * hump(q, chin, vec3(0.045, 0.022, 0.05));
    // a high round forehead in front of the brows
    let brow = m(0.0, 0.045, 0.092);
    q.z += 0.010 * hump(q, brow, vec3(0.06, 0.035, 0.06));
    q * vec3(1.06, 1.0, 1.0) * 0.60
}

/// The head of a sleeping newborn, its middle at the origin, crown up, looking along z.
#[must_use]
pub fn newborn() -> Vec<Thing> {
    let who: Person = persona_person(&PersonRecipe::woman(5, 1.75, 62.0)).expect("our own people always stand up");
    let p = Part {
        stance: Stance::default(),
        face: FaceMuscles { blink: [1.0; 2], zygomaticus_major: [0.12; 2], ..FaceMuscles::default() },
        hair: Cut { long: -0.195, full: 0.0, wave: 0.7, beard: 0.0, under: false, colour: vec3(0.80, 0.52, 0.22), seed: 4 },
        flesh: FLESH + 20,
        fall: 0.0,
        ..Part::new(who)
    };
    let played = play(&p, &|_, _| 0.0, Vec3::Z).expect("every bone is there");
    let mid = played.joints.crown + vec3(0.0, -0.115, 0.010);
    let mut out = Vec::new();
    for t in played.things {
        let mut t = t;
        let own: Vec<Vec3> = t.at.iter().map(|p| *p - mid).collect();
        t.tris.retain(|t| {
            t.iter().all(|i| {
                let q = own[*i as usize];
                q.y > -0.15 - 0.3 * q.z.min(0.0)
            })
        });
        t.at = own.iter().map(|p| younger(*p)).collect();
        // no brows to speak of yet
        if t.stuff == stuff::HAIR && t.tint.first().is_some_and(|c| c.x < 0.06) {
            let tint = t.tint.clone();
            t.tris.retain(|t| tint[t[0] as usize].x < 0.06);
        }
        t.smooth();
        out.push(t);
    }
    out
}

const SIDES: [f32; 2] = [1.0, -1.0];

fn dice(i: usize, k: f32) -> f32 {
    noise(vec3(i as f32 * 3.7 + 0.5, k * 5.3 + 0.5, k * 1.9 + 0.5)).mul_add(1.5, -0.25).clamp(0.0, 1.0)
}

/// The child in swaddling bands: neck at `at`, crown along `up`, face towards `front`.
fn swaddled(at: Vec3, up: Vec3, front: Vec3) -> Vec<Thing> {
    let y = up.normalize();
    let z = (front - y * y.dot(front)).normalize();
    let turn = Mat3::from_cols(y.cross(z), y, z);
    let put = |t: Thing, by: Vec3| t.moved(|p| at + turn * (p + by) * 1.14, |n| turn * n);
    let mut out: Vec<Thing> = newborn().into_iter().map(|t| put(t, vec3(0.0, 0.060, 0.010))).collect();
    // bands wound crosswise, one over the other, from the shoulders to the feet
    let long = 0.47;
    let body = sheet(
        [260, 420],
        |u, v| {
            let a = u * TAU;
            let round = |v: f32| ((v * 9.0).min(1.0) * ((1.0 - v) * 7.0).min(1.0)).max(0.0).sqrt();
            let wide = (0.088 - 0.030 * v + 0.010 * hump(vec3(v, 0.0, 0.0), vec3(0.22, 0.0, 0.0), Vec3::splat(0.18))) * round(v).max(0.02);
            let deep = wide * 0.86 + 0.012 * hump(vec3(v, a.sin(), 0.0), vec3(0.90, 1.0, 0.0), vec3(0.09, 0.8, 1.0));
            let lap = |t: f32| t - t.floor();
            let (one, two) = (lap(v * 7.5 + 0.55 * a.cos()), lap(v * 7.5 + 0.5 - 0.55 * a.cos()));
            let band = 0.0085 * one.max(two * 0.92) + 0.0018 * (rough(vec3(v * 30.0, a * 3.0, 2.0), 3) - 0.5);
            let out = 1.0 + band / wide.max(0.02);
            vec3(a.cos() * wide * out, 0.012 - v * long, a.sin() * deep * out)
        },
        |_| Vec3::ONE,
    );
    out.push(made(WHITE, stuff::CLOTH, put(body, Vec3::ZERO)));
    out
}

/// Loose straw on a heap: stalks between `from` and `to`, lying at `high(x, z)`.
fn straw(n: usize, from: Vec3, to: Vec3, long: f32, seed: f32, high: impl Fn(f32, f32) -> f32) -> Thing {
    let mut out = Thing { both: true, ..Thing::default() };
    for i in 0..n {
        let g = |k: f32| dice(i, k + seed);
        let p = vec2(from.x + (to.x - from.x) * g(1.0), from.z + (to.z - from.z) * g(2.0));
        let a = g(3.0) * TAU;
        let l = long * (0.5 + 0.8 * g(4.0));
        let lift = 0.035 * g(5.0);
        let path: Vec<Vec3> = (0..=6)
            .map(|k| {
                let t = k as f32 / 6.0 - 0.5;
                let q = p + vec2(a.cos(), a.sin() * 0.6) * l * t;
                vec3(q.x, high(q.x, q.y) + lift + 0.05 * (g(6.0) - 0.4) * (2.0 * t).powi(2), q.y)
            })
            .collect();
        let mut t = tube(&path, |_| 0.0029, 5);
        t.tint = vec![Vec3::splat(0.55 + 0.75 * g(7.0)); t.at.len()];
        out = with(out, t);
    }
    out
}

/// A board from `a` to `b`.
fn plank(a: Vec3, b: Vec3, wide: f32, thick: f32, face: Vec3, seed: i32) -> Thing {
    let y = (b - a).normalize();
    let z = (face - y * y.dot(face)).normalize();
    beam(a.midpoint(b), vec3(wide, a.distance(b), thick), Quat::from_mat3(&Mat3::from_cols(y.cross(z), y, z)), seed)
}

fn manger(mid: Vec3) -> Vec<Thing> {
    let (half, top) = (0.43, mid.y);
    let mut wood = Thing::default();
    let q = |x: f32, y: f32, z: f32| vec3(mid.x + x, y, mid.z + z);
    let mut n = 1;
    let mut add = |a: Vec3, b: Vec3, w: f32, t: f32, f: Vec3| {
        wood = with(std::mem::take(&mut wood), plank(a, b, w, t, f, n));
        n += 1;
    };
    for s in SIDES {
        // slanting sides, two boards each
        let f = vec3(0.0, -0.45, s);
        add(q(-half, top - 0.05, 0.235 * s), q(half, top - 0.05, 0.235 * s), 0.12, 0.026, f);
        add(q(-half + 0.02, top - 0.175, 0.175 * s), q(half - 0.02, top - 0.175, 0.175 * s), 0.12, 0.026, f);
        // crossed legs, let through
        let x = (half - 0.10) * s;
        add(q(x, -0.02, 0.25), q(x, top + 0.05, -0.27), 0.060, 0.050, Vec3::X);
        add(q(x + 0.05 * s, -0.02, -0.25), q(x + 0.05 * s, top + 0.05, 0.27), 0.060, 0.050, Vec3::X);
        add(q(half * s, top - 0.13, -0.20), q(half * s, top - 0.13, 0.20), 0.20, 0.024, Vec3::X);
    }
    add(q(-half + 0.10, 0.20, 0.0), q(half - 0.10, 0.20, 0.0), 0.05, 0.05, Vec3::Z);
    vec![made(EARTH, stuff::WOOD, wood)]
}

/// Posts, beams and a roof of thatch, open in front and behind.
fn stable(z: f32) -> Vec<Thing> {
    let (x, eave, ridge) = (0.985, 1.84, 2.25);
    let mut wood = Thing::default();
    let mut n = 20;
    let mut add = |a: Vec3, b: Vec3, w: f32, t: f32| {
        wood = with(std::mem::take(&mut wood), plank(a, b, w, t, Vec3::Z, n));
        n += 1;
    };
    add(vec3(-1.2, eave, z), vec3(1.2, eave, z), 0.105, 0.10);
    for s in SIDES {
        add(vec3(x * s, -0.05, z), vec3(x * s, eave, z + 0.01), 0.120, 0.12);
        add(vec3(x * s, eave - 0.36, z + 0.03), vec3((x - 0.32) * s, eave, z + 0.03), 0.070, 0.06);
        add(vec3(1.25 * s, eave - 0.115, z + 0.04), vec3(-0.03 * s, ridge, z + 0.04), 0.085, 0.07);
        add(vec3(0.42 * s, eave, z), vec3(0.30 * s, ridge - 0.12, z), 0.060, 0.05);
    }
    add(vec3(0.0, eave, z), vec3(0.0, ridge, z), 0.075, 0.06);
    // thatch: bundles of reed laid down the slope, their ends hanging over the edge
    let mut reed = Thing { both: true, ..Thing::default() };
    for s in SIDES {
        for i in 0..620 {
            let g = |k: f32| dice(i, k + s * 3.0);
            let layer = (i % 5) as f32;
            let t = (i as f32 + g(1.0) * 6.0) / 620.0;
            let along = vec3(-1.27 * s, ridge - eave + 0.115, 0.0);
            let top = vec3(1.27 * s, eave - 0.115, z) + along * (0.05 + 1.0 * t) + vec3(0.0, 0.070 + 0.020 * layer, 0.06 - 0.05 * layer + 0.05 * g(2.0));
            let down = vec3(0.90 * s, -0.42, 0.10 * (g(3.0) - 0.3)).normalize();
            let l = 0.17 + 0.10 * g(4.0);
            let p = [top, top + down * l * 0.5 + Vec3::Y * 0.004, top + down * l + vec3(0.0, -0.02 - 0.03 * g(5.0), 0.02)];
            let mut r = tube(&p, |t| 0.0085 * (1.0 - 0.5 * t), 6);
            r.tint = vec![Vec3::splat(0.45 + 0.75 * g(6.0)); r.at.len()];
            reed = with(reed, r);
        }
    }
    vec![made(EARTH, stuff::WOOD, wood), made(AMBER, stuff::LEAF, reed)]
}

/// A wing of three rows of feathers. `root` is where it grows, `s` the side it goes to.
fn wing(root: Vec3, s: f32, size: f32) -> Vec<Thing> {
    // the arm: up and out, then over
    let arm = |t: f32| root + vec3(s * (0.62 * t + 0.10 * (t * 3.1).sin()), 0.52 * (t * 2.0).sin() * (1.0 - 0.10 * t), -0.05 - 0.06 * t) * size;
    let feather = |from: Vec3, way: Vec3, long: f32, wide: f32, z: f32, k: usize| {
        let y = way.normalize();
        let x = vec3(y.y, -y.x, 0.0);
        let mut t = sheet(
            [14, 40],
            |u, v| {
                let a = (u - 0.5) * 2.0;
                let w = wide * 0.5 * (0.45 + 0.55 * step(0.0, 0.25, v)) * (1.0 - v.powi(5)).max(0.0).sqrt();
                from + y * long * v + x * (a * w) + x * (s * -0.10 * long * v * v) + Vec3::Z * (z + 0.012 * size * (1.0 - a * a) + 0.01 * v)
            },
            |_| Vec3::ONE,
        );
        t.tint = (0..t.at.len())
            .map(|i| {
                let (u, v) = ((i % 15) as f32 / 14.0, (i / 15) as f32 / 40.0);
                let a = (u - 0.5).abs() * 2.0;
                let barb = 0.5 + 0.5 * ((v * 34.0 - a * 5.0) * TAU * 0.5).sin();
                Vec3::splat(if a < 0.12 { 0.35 } else { (0.80 + 0.30 * barb) * (1.0 - 0.35 * a.powi(4)) * (0.88 + 0.2 * dice(k, 1.0)) })
            })
            .collect();
        t
    };
    let mut out = Vec::new();
    for (row, piece, n, long, wide, z) in [(0, TEAL, 15usize, 0.62f32, 0.090f32, 0.0f32), (1, RUBY, 14, 0.36, 0.078, 0.022), (2, BROCADE, 13, 0.19, 0.068, 0.044)] {
        let mut all = Thing { both: true, ..Thing::default() };
        for i in 0..n {
            let t = 0.06 + 0.94 * i as f32 / (n - 1) as f32;
            // close to the body they hang, at the tip they point out
            let a = (-88.0 + 62.0 * t.powf(1.6) + 5.0 * row as f32).to_radians();
            let way = vec3(s * a.cos(), a.sin(), 0.0);
            let l = long * size * (0.72 + 0.42 * (t * 2.4).sin());
            all = with(all, feather(arm(t), way, l, wide * size, z * size + 0.0009 * i as f32, i + 20 * row));
        }
        out.push(made(piece, stuff::LEAF, all));
    }
    let line: Vec<Vec3> = (0..=30).map(|i| arm(i as f32 / 30.0) + Vec3::Z * 0.055 * size).collect();
    let mut rim = tube(&line, |t| size * 0.042 * (1.0 - 0.55 * t), 14);
    rim.tint = rim.at.iter().map(|p| Vec3::splat(0.7 + 0.5 * noise(*p * 60.0))).collect();
    out.push(made(BROCADE, stuff::LEAF, rim));
    out
}

fn joy(eyes: f32) -> FaceMuscles {
    FaceMuscles { zygomaticus_major: [0.28; 2], frontalis_inner: [0.30; 2], blink: [eyes; 2], ..FaceMuscles::default() }
}

/// Hands folded before the breast, `hold` between the wrists.
fn prayer(sp: &Spot, hold: Vec3) -> [Hand; 2] {
    let (f, l) = (sp.front(), sp.left());
    SIDES.map(|s| sp.hand(hold + l * 0.030 * s, vec3(0.8 * s, -1.0, 0.0), Vec3::Y * 0.8 + f * 0.5 - l * 0.35 * s, -l * s - f * 0.2, 0.42))
}

/// Gold round someone in heaven, in rays.
fn glory(at: Vec3, r: f32) -> Thing {
    let mut t = disc(at, Vec3::Z, r);
    t = with(t, sheet([500, 500], |u, v| at + vec3((u - 0.5) * 2.0 * r, (v - 0.5) * 2.0 * r, 0.002), |_| Vec3::ONE));
    let own = t.at.clone();
    let edge = |a: f32| r * (0.90 + 0.10 * (1.0 - 2.0 * (a * 8.0).sin().abs().powf(0.7)).max(-0.6));
    let polar = |p: Vec3| ((p - at).truncate().length(), (p.y - at.y).atan2(p.x - at.x));
    t.tris.retain(|t| {
        t.iter().all(|i| {
            let (d, a) = polar(own[*i as usize]);
            d < edge(a)
        })
    });
    t.tint = own
        .iter()
        .map(|p| {
            let (d, a) = polar(*p);
            let ray = (a * 32.0).cos() * 0.5 + 0.5;
            let rim = if (d - edge(a) + 0.030).abs() < 0.008 { 0.25 } else { 1.0 };
            vec3(1.0, 1.0 + 0.2 * (1.0 - d / r), 1.0 + 1.2 * (0.7 - d / r).max(0.0)) * (1.35 - 0.55 * d / r) * (0.55 + 0.60 * ray) * rim
        })
        .collect();
    t
}

/// The star over the town: eight points, four long.
fn star(at: Vec3, r: f32) -> Thing {
    let mut t = Thing { both: true, ..Thing::default() };
    t.at.push(at + Vec3::Z * 0.03);
    t.tint.push(vec3(1.0, 1.3, 2.4));
    for i in 0..16 {
        let a = i as f32 / 16.0 * TAU + std::f32::consts::FRAC_PI_2;
        let k = if i % 2 == 1 {
            0.24
        } else if i % 4 == 0 {
            1.0
        } else {
            0.58
        };
        let k = if i == 8 { 1.7 } else { k };
        t.at.push(at + vec3(a.cos(), a.sin(), 0.0) * r * k);
        t.tint.push(Vec3::splat(1.0));
    }
    t.tris = (0..16).map(|i| [0, 1 + i, 1 + (i + 1) % 16]).collect();
    t.smooth();
    t
}

/// The scroll in the angel's hands.
fn scroll(a: Vec3, b: Vec3, text: &str) -> Thing {
    let line = matsynth::script::Line::new(text);
    let long = a.distance(b);
    let h = 0.125;
    let pen = ((long - 0.06) / line.long).min(h / 9.5);
    let n = [(long / 0.0012) as u32, (h / 0.0012) as u32];
    let mut t = sheet(n, |u, v| a.lerp(b, u) + vec3(0.0, (v - 0.5) * h - 0.055 * (1.0 - (2.0 * u - 1.0).powi(2)) + 0.010 * (u * 12.0).sin(), 0.02 * (u * 9.0).sin()), |_| Vec3::ONE);
    let w = n[0] as usize + 1;
    t.tint = (0..t.at.len())
        .map(|i| {
            let (x, y) = ((i % w) as f32 / n[0] as f32 * long, (i / w) as f32 / n[1] as f32 * h);
            let q = vec2(x - long * 0.5 + line.long * 0.5 * pen, y - h * 0.5 + 3.35 * pen) / pen;
            let rim = (y - 0.007).abs().min((y - h + 0.007).abs()) < 0.0016;
            Vec3::splat(if line.ink(q.to_array()) || rim { 0.02 } else { 1.0 })
        })
        .collect();
    t.normals = vec![vec3(-0.4, 0.4, 0.82).normalize(); t.at.len()];
    t
}

/// A bank of cloud.
fn cloud(mid: Vec3, wide: f32, high: f32, n: usize, seed: f32) -> Thing {
    let bars = (0..n)
        .map(|i| {
            let u = (i as f32 + 0.5) / n as f32 - 0.5;
            let r = high * (0.38 + 0.42 * dice(i, seed)) * (1.0 - 1.2 * u * u);
            let p = mid + vec3(u * wide, (dice(i, seed + 1.0) - 0.5) * high * 0.7, (dice(i, seed + 2.0) - 0.5) * 0.12);
            (p, r, p + Vec3::X * 0.01, r)
        })
        .collect();
    let mut t = melted(bars, 0.022, 0.007);
    for (p, n) in t.at.iter_mut().zip(&t.normals) {
        // billows on billows
        let b = |k: f32| 1.0 - (2.0 * noise(*p * k + 5.0) - 1.0).abs();
        *p += *n * high * (0.26 * b(13.0) + 0.13 * b(29.0) - 0.15);
    }
    t.smooth();
    t.tint = t.at.iter().map(|p| Vec3::splat(0.85 + 0.30 * rough(*p * 8.0, 3))).collect();
    t
}

/// A clear night: cut glass, darker upwards, the stars scraped out of the paint.
fn night() -> Thing {
    let mut t = sky(-7.0, 11.0, -1.0, 7.0, 0.35);
    for (p, c) in t.at.iter().zip(&mut t.tint) {
        *c = c.lerp(Vec3::splat(0.85), 0.45) * (0.66 - 0.07 * (p.y - 1.0).clamp(0.0, 4.0));
        let q = vec2(p.x, p.y) / 0.42;
        let cell = q.floor();
        let g = |k: f32| dice((cell.x * 13.0 + cell.y * 57.0 + 900.0) as usize, k);
        let d = (q - cell - vec2(0.2 + 0.6 * g(1.0), 0.2 + 0.6 * g(2.0))) * 0.42;
        let r = 0.030 + 0.035 * g(3.0);
        // four thin points and a round heart
        if d.length() < r * 0.36 || (d.x.abs().min(d.y.abs()) < 0.0065 && d.length() < r) {
            *c = vec3(3.2, 2.6, 1.8);
        }
    }
    t
}

fn lantern(at: Vec3) -> Vec<Thing> {
    let (r, h) = (0.058, 0.150);
    let mut iron = with(tube(&[at - Vec3::Y * h, at - Vec3::Y * (h - 0.016)], |_| r * 1.2, 24), tube(&[at, at + Vec3::Y * 0.02, at + Vec3::Y * 0.065], |t| r * (1.25 - 1.0 * t), 24));
    for i in 0..6 {
        let a = i as f32 / 6.0 * TAU + 0.3;
        let d = vec3(a.cos(), 0.0, a.sin()) * r * 1.03;
        iron = with(iron, tube(&[at - Vec3::Y * h + d, at + d], |_| 0.005, 6));
    }
    let ring: Vec<Vec3> = (0..=20)
        .map(|i| {
            let a = i as f32 / 20.0 * TAU;
            at + vec3(a.cos() * 0.032, 0.095 + a.sin() * 0.032, 0.0)
        })
        .collect();
    iron = with(iron, tube(&ring, |_| 0.0055, 7));
    let n = iron.at.len();
    let mut glass = tube(&[at - Vec3::Y * h * 0.95, at], |_| r * 0.95, 24);
    let flame = at - Vec3::Y * h * 0.55;
    glass.tint = glass.at.iter().map(|p| vec3(1.2, 1.1, 0.9) * (1.5 - 6.0 * p.distance(flame)).max(0.5)).collect();
    vec![Thing { tint: vec![Vec3::splat(0.35); n], ..made(STEEL, stuff::METAL, iron) }, made(HALO, stuff::HALO, glass)]
}

/// Christ is born.
#[must_use]
pub fn holy_night() -> Scene {
    // the child, his head raised on the straw, turned to his mother and to us
    let neck = vec3(-0.115, 0.835, 0.45);
    let up = vec3(-0.84, 0.44, -0.08);
    let mut things = swaddled(neck, up, vec3(0.30, 0.52, 0.80));
    let head = neck + up.normalize() * 0.075;
    things.push(made(HALO, stuff::HALO, disc(head - vec3(0.0, 0.0, 0.13), Vec3::Z, 0.165)));
    let mid = vec3(0.03, 0.66, 0.42);
    things.extend(manger(mid));
    let heap = move |x: f32, z: f32| {
        let q = vec2((x - mid.x) / 0.46, (z - mid.z) / 0.27);
        let over = (q.length() - 0.9).max(0.0);
        mid.y - 0.02 + 0.10 * (1.0 - 0.6 * q.length_squared()).max(0.0) + 0.07 * step(0.10, -0.35, x) - 1.1 * over
    };
    let mut litter = straw(1200, mid - vec3(0.46, 0.0, 0.27), mid + vec3(0.46, 0.0, 0.29), 0.20, 0.0, heap);
    // none of it lies over the linen
    let own = litter.at.clone();
    litter.tris.retain(|t| !t.iter().any(|i| (-0.31..0.23).contains(&own[*i as usize].x) && own[*i as usize].z > 0.40));
    things.push(made(AMBER, stuff::LEAF, litter));
    let bed = sheet(
        [90, 60],
        |u, v| {
            let (x, z) = (mid.x + (u - 0.5) * 0.84, mid.z + (v - 0.5) * 0.46);
            vec3(x, heap(x, z) - 0.012, z)
        },
        |p| Vec3::splat(0.30 + 0.3 * rough(p * 30.0, 2)),
    );
    things.push(made(AMBER, stuff::LEAF, bed));
    // a linen under him, hanging over the front of the crib
    let linen = sheet(
        [200, 260],
        |u, v| {
            let x = -0.29 + 0.50 * u;
            // over the straw to the front board, round its edge, and down in folds
            let (flat, bend) = (0.335, 0.025);
            let long = flat + bend * TAU / 4.0 + 0.33 + 0.05 * (2.0 * u - 1.0).powi(2);
            let (d, top) = (long * v, heap(x, 0.60) + 0.030);
            let crease = 0.012 * (rough(vec3(u * 9.0, v * 7.0, 1.0), 3) - 0.5);
            if d < flat {
                return vec3(x, heap(x, (0.36 + d).min(0.60)) + 0.030 + crease, 0.36 + d);
            }
            let a = ((d - flat) / bend).min(TAU / 4.0);
            let down = (d - flat - bend * TAU / 4.0).max(0.0);
            let deep = 0.030 * (down / 0.33).powf(0.7);
            let fold = u * 26.0 + 1.6 * (u * 7.0).sin() + 1.5 * down;
            vec3(x + 0.35 * deep * fold.cos(), top - bend * (1.0 - a.cos()) - down, 0.36 + flat + bend * a.sin() + deep * (1.0 + fold.sin()) + crease * 0.6)
        },
        |_| Vec3::ONE,
    );
    things.push(made(WHITE, stuff::CLOTH, linen));

    let who = woman(5, 1.68, 58.0);
    let sp = Spot::new(&who, vec3(-0.58, 0.0, 0.12), 60.0);
    let mut s = kneeling();
    s.head = vec3(10.0, -30.0, 6.0);
    s.hands = prayer(&sp, sp.at + sp.front() * 0.31 + Vec3::Y * 1.00);
    let mut m = mary(s, sp.at, sp.turn);
    m.face = joy(0.42);
    m.look = vec3(0.1, 0.5, 1.0);

    let who = man(61, 1.78, 76.0);
    let sp = Spot::new(&who, vec3(-0.25, 0.0, -0.44), 10.0);
    let lamp = vec3(0.045, 1.42, -0.10);
    let mut s = standing();
    s.tilt = vec3(5.0, 0.0, 0.0);
    s.bend = vec3(12.0, 0.0, 0.0);
    s.head = vec3(20.0, -4.0, 0.0);
    s.hands = [
        sp.hand(lamp + vec3(0.0, 0.115, -0.085), vec3(0.8, -1.0, 0.0), vec3(-0.15, 0.10, 1.0), vec3(-0.5, -0.8, 0.0), 0.85),
        Hand { at: vec3(-0.03, 1.24, 0.27), elbow: vec3(-0.8, -0.9, 0.1), fingers: vec3(0.75, 0.6, 0.1), palm: vec3(0.0, 0.0, -1.0), curl: 0.15 },
    ];
    let size = measure(&who);
    let joseph = Part {
        stance: s,
        at: sp.at,
        turn: sp.turn,
        face: joy(0.40),
        clothes: vec![(tunic(&size, 0.6, 0.04, 0.95, true), VIOLET), (mantle(&size, 0.6, 0.16, true, 0.0), GREEN)],
        hair: Cut { beard: 0.075, long: -0.06, wave: 0.8, colour: vec3(0.52, 0.42, 0.34), seed: 22, ..Cut::default() },
        flesh: FLESH + 9,
        halo: Some((HALO, 0.18)),
        look: vec3(0.0, 0.7, 1.0),
        ..Part::new(who)
    };

    // the old shepherd is on his knees, the young one has come up behind him
    let who = man(52, 1.74, 74.0);
    let sp = Spot::new(&who, vec3(0.66, 0.0, 0.14), -60.0);
    let mut s = kneeling();
    s.tilt = vec3(12.0, 0.0, 0.0);
    s.bend = vec3(12.0, 0.0, 0.0);
    s.head = vec3(6.0, 4.0, 0.0);
    s.hands = prayer(&sp, sp.at + sp.front() * 0.44 + Vec3::Y * 0.92);
    let size = measure(&who);
    let old = Part {
        stance: s,
        at: sp.at,
        turn: sp.turn,
        face: joy(0.25),
        clothes: vec![(tunic(&size, 0.4, 0.30, 0.9, true), TEAL), (mantle(&size, 0.5, 0.30, false, 0.14), RUBY)],
        hair: Cut { beard: 0.10, long: -0.10, wave: 0.8, colour: vec3(0.88, 0.86, 0.80), seed: 25, ..Cut::default() },
        flesh: FLESH + 10,
        look: vec3(0.0, 0.8, 1.0),
        ..Part::new(who)
    };
    let who = man(12, 1.72, 66.0);
    let sp = Spot::new(&who, vec3(0.78, 0.0, -0.50), -28.0);
    let crook = vec3(0.905, 0.0, -0.17);
    let mut s = standing();
    s.bend = vec3(8.0, 0.0, 0.0);
    s.head = vec3(16.0, 6.0, -4.0);
    s.hands = [
        sp.hand(vec3(crook.x - 0.035, 1.22, crook.z - 0.080), vec3(0.8, -1.0, 0.0), vec3(0.0, 0.15, 1.0), vec3(1.0, 0.0, 0.1), 0.85),
        Hand { at: vec3(-0.02, 1.24, 0.24), elbow: vec3(-0.8, -0.9, 0.1), fingers: vec3(0.75, 0.6, 0.1), palm: vec3(0.0, 0.0, -1.0), curl: 0.15 },
    ];
    let size = measure(&who);
    let young = Part {
        stance: s,
        at: sp.at,
        turn: sp.turn,
        face: joy(0.25),
        clothes: vec![(tunic(&size, 0.4, 0.40, 0.9, true), BROCADE), (mantle(&size, 0.4, 0.45, true, 0.0), BLUE)],
        hair: Cut { long: -0.07, wave: 1.0, full: 1.3, colour: vec3(0.34, 0.19, 0.09), seed: 28, ..Cut::default() },
        flesh: FLESH + 11,
        look: vec3(-0.1, 0.8, 1.0),
        ..Part::new(who)
    };

    // the angel over the roof
    let who = woman(14, 1.75, 60.0);
    let mut s = standing();
    s.head = vec3(10.0, 0.0, 5.0);
    s.hands = SIDES.map(|e| Hand { at: vec3(0.50 * e, 1.13, 0.24), elbow: vec3(0.6 * e, -1.0, -0.3), fingers: vec3(0.25 * e, 0.1, 1.0), palm: vec3(-0.9 * e, 0.0, 0.1), curl: 0.75 });
    let size = measure(&who);
    let angel = Part {
        stance: s,
        face: joy(0.30),
        clothes: vec![(tunic(&size, 0.7, 0.04, 0.95, true), WHITE), (mantle(&size, 0.4, 0.5, true, 0.0), ROSE)],
        hair: Cut { long: 0.06, wave: 1.0, full: 1.2, colour: vec3(0.95, 0.62, 0.20), seed: 9, ..Cut::default() },
        flesh: FLESH + 16,
        halo: Some((HALO, 0.18)),
        look: vec3(0.0, 0.9, 2.0),
        ..Part::new(who)
    };
    let k = 0.64;
    let high = vec3(0.0, 1.96, -0.95);
    let mut played = cast(vec![m, joseph, old, young, angel], path);
    let air = played.pop().expect("five were called");
    let wrist = air.joints.wrist.map(|p| high + p * k);
    things.extend(air.things.into_iter().map(|t| {
        // what the cloud hides is left out, or it would show under the roof
        let own = t.at.clone();
        let mut t = t.moved(|p| high + p * k, |n| n);
        t.tris.retain(|t| own[t[0] as usize].y > 0.55);
        t
    }));
    for s in SIDES {
        things.extend(wing(high + vec3(0.06 * s, 1.36, -0.12) * k, s, 0.78));
    }
    things.push(made(HALO, stuff::HALO, glory(high + vec3(0.0, 1.32, 0.0) * k - Vec3::Z * 0.35, 0.56)));
    let hold = |i: usize, s: f32| wrist[i] + vec3(0.02 * s, 0.0, 0.085);
    things.push(made(SCROLL, stuff::FRAME, scroll(hold(1, -1.0) - Vec3::X * 0.11, hold(0, 1.0) + Vec3::X * 0.11, "Gloria in excelsis Deo")));
    things.push(made(WHITE, stuff::STONE, cloud(vec3(0.0, 2.42, -0.78), 0.95, 0.20, 26, 3.0)));
    things.push(made(ROSE, stuff::STONE, cloud(vec3(0.0, 2.33, -0.62), 1.15, 0.17, 30, 7.0)));

    // the lantern hangs from Joseph's hand
    let fist = played[1].joints.wrist[0] + vec3(-0.012, -0.012, 0.080);
    things.extend(lantern(fist - Vec3::Y * 0.110));
    things.extend(take(&mut played));
    let set = |all: Vec<Thing>, at: Vec3, turn: f32| {
        let q = Quat::from_rotation_y(turn.to_radians());
        all.into_iter().map(move |t| t.moved(|p| at + q * p, |n| q * n))
    };
    things.extend(set(ox(vec3(0.0, 1.47, 0.0), vec3(-0.20, -0.74, 0.62), WOOD, FRAME), vec3(0.385, 0.0, -0.42), -6.0));
    things.extend(set(donkey(vec3(0.0, 1.47, 0.0), vec3(0.30, -0.70, 0.66), STONE), vec3(-0.72, 0.0, -0.50), 14.0));
    things.extend(set(lamb(vec3(-0.35, 0.18, 1.0), WHITE, FLESH + 25), vec3(0.42, 0.0, 0.84), -52.0));
    // the crook
    let mut line = vec![vec3(crook.x, 0.0, crook.z), vec3(crook.x, 1.0, crook.z), vec3(crook.x, 1.70, crook.z)];
    line.extend((0..=16).map(|i| {
        let a = i as f32 / 16.0 * 4.0;
        vec3(crook.x - 0.065 + 0.065 * a.cos(), 1.74 + 0.085 * a.sin(), crook.z)
    }));
    things.push(made(WOOD, stuff::WOOD, tube(&line, |_| 0.0125, 10)));
    things.extend(stable(-0.28));
    things.push(soil(path));
    things.push(made(AMBER, stuff::LEAF, straw(260, vec3(-0.9, 0.0, 0.55), vec3(0.9, 0.0, 1.1), 0.20, 9.0, |x, z| path(x, z) + 0.004)));
    for i in 0..6 {
        let x = [-0.94, -0.80, -0.15, 0.10, 0.86, 0.97][i];
        things.push(made(LEAF, stuff::LEAF, grass(vec3(x, path(x, 1.0) - 0.01, 1.0), 0.12, 60 + i as i32)));
    }
    things.push(made(TOWN, stuff::STONE, town(vec3(-0.2, 1.00, -4.6), 5.4, 1.15, 21)));
    let hill = sheet(
        [140, 40],
        |u, v| {
            let x = (u - 0.5) * 8.0;
            vec3(x, (0.95 + 0.40 * noise(vec3(x * 0.8 + 11.0, 4.0, 0.0))) * (1.0 - v) - v * 0.5, -3.6 + v * 1.6)
        },
        |p| Vec3::splat(0.55 + 0.7 * rough(p * 5.0, 4)),
    );
    things.push(made(HILL, stuff::LEAF, hill));
    things.push(made(HALO, stuff::HALO, star(vec3(-0.80, 2.42, -1.4), 0.14)));
    things.push(night());
    Scene { things, at: vec3(0.0, 1.62, 0.0), high: 3.50, lamp: vec3(-0.60, 0.70, 0.75), glow: Some((head + vec3(0.10, 0.12, 0.22), 0.55)) }
}
