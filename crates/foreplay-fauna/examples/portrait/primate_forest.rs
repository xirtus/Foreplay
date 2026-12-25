//! The floor of a mountain forest: litter, herbs, ferns and stems, and the
//! green light behind them.

use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::primate::body::{BOUGH, Body, mirror};
use foreplay_fauna::primate::{Kind, Rest};
use foreplay_fauna::shape::{flow, noise};
use std::f32::consts::TAU;

const EARTH: u16 = 20;
const LEAF: u16 = 21;
const DEAD: u16 = 22;
const BARK: u16 = 23;

/// Height of the ground; under hands and feet it is trodden flat.
fn rise(prints: &[Vec2], x: f32, z: f32) -> f32 {
    let p = vec3(x, 0.0, z);
    let wild = 0.10 * noise(p * 0.45 + 3.0) + 0.045 * noise(p * 1.7) + 0.012 * noise(p * 7.0);
    let near = prints.iter().map(|q| q.distance(vec2(x, z))).fold(f32::MAX, f32::min);
    (wild + 0.03) * smooth(0.16, 0.75, near) - 0.004 + 0.003 * noise(p * 22.0)
}

/// A blade with a fold along its middle that droops from `root`.
fn blade(tris: &mut Vec<Tri>, kind: u16, root: Vec3, way: Vec3, [long, wide, droop]: [f32; 3], colour: Vec3, steps: usize, point: f32) {
    let side = way.cross(Vec3::Y).normalize_or(Vec3::X);
    let at = |u: f32, v: f32| {
        let x = u * 2.0 - 1.0;
        let half = wide * 0.5 * ((v + 0.02).powf(0.55) * (1.0 - v).max(0.0).powf(point) * 1.75);
        let up = side.cross(way).normalize_or(Vec3::Y);
        root + way * long * v + Vec3::NEG_Y * droop * long * v * v + side * x * half + up * (x.abs() * 0.30 - 0.05) * half + up * 0.03 * wide * (v * 23.0 + x).sin()
    };
    sheet(tris, kind, 4, steps, |u, v| {
        let e = 0.03;
        let (a, b) = (at(u + e, v) - at(u - e, v), at(u, (v + e).min(1.0)) - at(u, (v - e).max(0.0)));
        let n = b.cross(a).normalize_or(Vec3::Y);
        Corner { p: at(u, v), n: if n.y < 0.0 { -n } else { n }, colour, uv: vec2(u, v) }
    });
}

/// A mossy bough along `path`, `t` in metres to both sides.
fn bough(tris: &mut Vec<Tri>, path: impl Fn(f32) -> Vec3, thick: f32, long: f32) {
    sheet(tris, BARK, 48, 420, |u, v| {
        let t = (v * 2.0 - 1.0) * long;
        let way = (path(t + 0.01) - path(t - 0.01)).normalize_or(Vec3::Z);
        let side = way.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = side.cross(way);
        let (s, c) = (u * TAU).sin_cos();
        let n = side * c + up * s;
        let q = vec3(c * 1.5, t / thick * 0.35, s * 1.5);
        // Knobbly, but even where it is held and trodden.
        let r = thick * (1.0 + (0.10 * noise(q) + 0.05 * noise(q * 3.0)) * smooth(0.0, 0.8, t.abs()) + 0.02 * noise(q * 6.0));
        Corner { p: path(t) + n * r, n, colour: Vec3::ZERO, uv: vec2(u, v) }
    });
}

/// Grows it round the animal, open towards the `camera`; gives back the height of the ground.
pub fn grow(tris: &mut Vec<Tri>, body: &Body, camera: Vec3, kind: &Kind) -> impl Fn(f32, f32) -> f32 + use<> {
    let mut prints: Vec<Vec2> = Vec::new();
    for side in 0..2 {
        for r in body.rays[side].iter().flatten() {
            for p in r.joints {
                let p = if side == 0 { p } else { mirror(p) } * 0.001;
                prints.push(vec2(p.x, p.z));
            }
        }
    }
    // Of one in the trees, the floor lies deep below.
    let deep = if kind.rest == Rest::Trunk { 1.5 } else { 0.0 };
    if kind.rest != Rest::Ground {
        prints.clear();
    }
    prints.push(vec2(1e3, 1e3));
    let ground = move |x: f32, z: f32| rise(&prints, x, z) - deep;
    match kind.rest {
        Rest::Ground => {}
        Rest::Trunk => bough(tris, |t| vec3(0.10 * (t * 1.3).sin(), -0.075 - 0.05 * t * t, 0.1 + t) , 0.075, 2.4),
        Rest::Bough => {
            let at = kind.bough() * 0.001;
            bough(tris, move |t| at + vec3(t, 0.05 * (t * 1.1).sin() * t.abs().min(1.0), 0.06 * t * t), BOUGH * 0.001, 2.6);
        }
    }
    let mut rng = Rng(4242);
    let far = |u: f32| {
        let t = u * 2.0 - 1.0;
        t.signum() * (2.2 * t.abs() + 14.0 * t.abs().powi(4))
    };
    sheet(tris, EARTH, 420, 420, |u, v| {
        let (x, z) = (far(u), far(v) + 0.4);
        let e = 0.006;
        let n = vec3(ground(x - e, z) - ground(x + e, z), 2.0 * e, ground(x, z - e) - ground(x, z + e));
        Corner { p: vec3(x, ground(x, z), z), n: n.normalize(), colour: Vec3::ZERO, uv: Vec2::ZERO }
    });
    let stands = |x: f32, z: f32| vec2(x / 0.42, (z - 0.35) / 0.85).length();
    let spot = |rng: &mut Rng, wide: f32| {
        let r = rng.next().sqrt() * wide;
        let a = rng.next() * TAU;
        vec2(a.cos() * r, a.sin() * r + 0.4)
    };
    let sight = vec2(camera.x, camera.z).normalize_or(Vec2::Y);
    let clear = |p: Vec2| {
        let q = p - vec2(0.0, 0.4);
        q.dot(sight) > 0.9 && q.perp_dot(sight).abs() < 1.1 + 0.1 * q.length()
    };
    // Dead leaves.
    for _ in 0..14000 {
        let p = spot(&mut rng, 4.0);
        let a = rng.next() * TAU;
        let way = vec3(a.cos(), 0.25 * (rng.next() - 0.4), a.sin()).normalize();
        let long = 0.03 + 0.11 * rng.next().powi(2);
        let c = vec3(0.115, 0.060, 0.028).lerp(vec3(0.22, 0.135, 0.065), rng.next()) * (0.4 + 0.8 * rng.next());
        blade(tris, DEAD, vec3(p.x, ground(p.x, p.y) + 0.004 + 0.010 * rng.next(), p.y), way, [long, long * 0.5, 0.35 * (rng.next() - 0.5)], c, 5, 0.6);
    }
    let green = |rng: &mut Rng| vec3(0.040, 0.085, 0.016).lerp(vec3(0.085, 0.150, 0.030), rng.next()) * (0.7 + 0.5 * rng.next());
    // Grass in tufts.
    for _ in 0..1500 {
        let p = spot(&mut rng, 5.5);
        if stands(p.x, p.y) < 0.95 && rng.next() < 0.85 {
            continue;
        }
        let c = green(&mut rng);
        for _ in 0..5 {
            let q = p + rng.disc() * 0.035;
            let a = rng.next() * TAU;
            let way = vec3(0.45 * a.cos(), 1.0, 0.45 * a.sin()).normalize();
            blade(tris, LEAF, vec3(q.x, ground(q.x, q.y) - 0.005, q.y), way, [0.08 + 0.17 * rng.next(), 0.005 + 0.004 * rng.next(), 0.5 * rng.next()], c, 6, 1.0);
        }
    }
    // Broad herbs: a stem with leaves all round.
    for _ in 0..520 {
        let p = spot(&mut rng, 7.0);
        let off = stands(p.x, p.y);
        if off < 1.35 || clear(p) {
            continue;
        }
        let c = green(&mut rng);
        let tall = (0.10 + 0.32 * rng.next()) * smooth(1.2, 2.6, off).max(0.35);
        let foot = vec3(p.x, ground(p.x, p.y), p.y);
        let many = 5 + (rng.next() * 7.0) as usize;
        for k in 0..many {
            let t = (k as f32 + 0.6) / many as f32;
            let a = k as f32 * 2.4 + rng.next();
            let way = vec3(a.cos(), 0.35, a.sin()).normalize();
            let long = tall * (0.30 + 0.28 * rng.next());
            blade(tris, LEAF, foot + Vec3::Y * tall * t, way, [long, long * 0.55, 0.45], c * (0.8 + 0.5 * t), 9, 0.7);
        }
        blade(tris, LEAF, foot, Vec3::new(0.02, 1.0, 0.03).normalize(), [tall, 0.007, 0.0], c * 0.7, 4, 0.2);
    }
    // Bushes behind, taller than the animal.
    for _ in 0..230 {
        let a = rng.next() * TAU;
        let r = 4.2 + 9.0 * rng.next();
        let p = vec2(a.cos() * r, a.sin() * r + 0.4);
        if (p - vec2(0.0, 0.4)).normalize().dot(sight) > 0.5 {
            continue;
        }
        let c = green(&mut rng) * 0.85;
        let tall = 0.7 + 1.5 * rng.next();
        let foot = vec3(p.x, ground(p.x, p.y), p.y);
        for k in 0..70 {
            let t = (k as f32 + 0.6) / 70.0;
            let a = k as f32 * 2.4 + rng.next();
            let out = vec3(a.cos(), 0.0, a.sin()) * tall * 0.38 * rng.next();
            let long = 0.13 + 0.16 * rng.next();
            blade(tris, LEAF, foot + out + Vec3::Y * tall * t, vec3(a.cos(), 0.25, a.sin()).normalize(), [long, long * 0.5, 0.4], c * (0.45 + 0.8 * t), 5, 0.7);
        }
    }
    // Ferns.
    for _ in 0..46 {
        let p = spot(&mut rng, 6.5);
        if stands(p.x, p.y) < 1.9 || clear(p) {
            continue;
        }
        let foot = vec3(p.x, ground(p.x, p.y), p.y);
        let c = green(&mut rng);
        for k in 0..9 {
            let a = k as f32 * 0.7 + rng.next() * 0.5;
            let way = vec3(a.cos() * 0.75, 0.75, a.sin() * 0.75).normalize();
            let long = 0.40 + 0.35 * rng.next();
            let spine = |t: f32| foot + way * long * t + Vec3::NEG_Y * 0.55 * long * t * t;
            for i in 2..26 {
                let t = i as f32 / 26.0;
                let on = (spine(t + 0.02) - spine(t)).normalize();
                let side = on.cross(Vec3::Y).normalize_or(Vec3::X);
                let own = long * 0.26 * (1.0 - t).powf(0.8) * smooth(0.0, 0.25, t);
                for s in [1.0, -1.0] {
                    blade(tris, LEAF, spine(t), (side * s + on * 0.45).normalize(), [own, own * 0.22 + 0.004, 0.2], c, 4, 0.5);
                }
            }
        }
    }
    // Stems further back.
    for k in 0..16 {
        let a = 0.6 + k as f32 * 0.39 + 0.3 * rng.next();
        let r = 4.5 + 6.0 * rng.next();
        let foot = vec2(a.cos() * r, a.sin() * r + 0.4);
        let thick = 0.05 + 0.16 * rng.next().powi(2);
        let lean = Quat::from_rotation_z((rng.next() - 0.5) * 0.35) * Quat::from_rotation_x((rng.next() - 0.5) * 0.3);
        sheet(tris, BARK, 28, 90, |u, v| {
            let (s, c) = (u * TAU).sin_cos();
            let y = v * 7.0;
            let q = vec3(c, y * 1.2, s);
            let rough = 1.0 + 0.10 * noise(q * vec3(4.0, 0.6, 4.0) + k as f32) + 0.5 * (-y * 3.0).exp();
            let n = lean * vec3(c, 0.0, s);
            Corner { p: vec3(foot.x, -0.1, foot.y) + lean * vec3(c * thick * rough, y, s * thick * rough), n, colour: Vec3::ZERO, uv: vec2(u, y) }
        });
    }
    ground
}

pub fn matter(kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
    let plain = |colour: Vec3, rough: f32, n: Vec3| Matter { colour, through: Vec3::ZERO, rough, gloss: 0.035, n, film: Vec2::ZERO };
    Some(match kind {
        EARTH => {
            let q = c.p * 60.0;
            let near = smooth(0.006, 0.001, fine);
            let moss = smooth(0.0, 0.5, noise(c.p * 2.3) + 0.4 * noise(c.p * 9.0));
            let soil = vec3(0.040, 0.026, 0.016).lerp(vec3(0.030, 0.050, 0.014), moss);
            plain(soil * (1.0 + 0.5 * noise(q)), 0.9, (c.n + flow(q) * 0.5 * near).normalize())
        }
        LEAF => {
            // Veins off the middle.
            let x = (c.uv.x * 2.0 - 1.0).abs();
            let vein = (1.0 - ((c.uv.y * 9.0 - x * 1.6).fract() - 0.5).abs() * 14.0).max(1.0 - x * 16.0).clamp(0.0, 1.0);
            let colour = c.colour * (1.0 + 0.25 * vein + 0.2 * noise(c.p * 40.0));
            Matter { through: colour * vec3(1.0, 1.05, 0.35), ..plain(colour, 0.42, c.n) }
        }
        DEAD => Matter { through: c.colour * 0.3, ..plain(c.colour * (1.0 + 0.35 * noise(c.p * 90.0)), 0.6, c.n) },
        BARK => {
            let q = c.p * vec3(28.0, 7.0, 28.0);
            let moss = smooth(0.1, 0.6, noise(c.p * 3.0) + 0.3 * c.n.x);
            plain(vec3(0.050, 0.040, 0.030).lerp(vec3(0.035, 0.055, 0.015), moss) * (1.0 + 0.5 * noise(q)), 0.85, (c.n + flow(q) * 0.45).normalize())
        }
        _ => return None,
    })
}

/// Leaves and light far out of focus.
pub fn behind(d: Vec3) -> Vec3 {
    let shade = smooth(-0.4, 0.5, noise(d * 6.0) + 0.5 * noise(d * 14.0));
    let mut c = vec3(0.016, 0.026, 0.011).lerp(vec3(0.075, 0.125, 0.040), shade * smooth(-0.25, 0.3, d.y));
    for (k, size, high) in [(17.0f32, 0.55f32, 0.07f32), (34.0, 0.5, 0.10), (61.0, 0.5, 0.09), (97.0, 0.45, 0.06)] {
        // Round soft lights, some green, a few white.
        let q = d * k;
        let cell = q.floor();
        for i in 0..27 {
            let at = cell + vec3((i % 3) as f32, (i / 3 % 3) as f32, (i / 9) as f32) - 1.0;
            let h = foreplay_fauna::shape::hash(at + k);
            if h < 0.62 {
                continue;
            }
            let mid = at + vec3(h * 7.0 % 1.0, h * 13.0 % 1.0, h * 29.0 % 1.0);
            let disc = smooth(size, size * 0.72, q.distance(mid));
            let hue = if h > 0.955 { vec3(1.0, 1.05, 0.75) } else { vec3(0.55, 0.95, 0.22) };
            c = c.lerp(c + hue * high * (0.4 + 1.6 * smooth(-0.1, 0.4, d.y)), disc);
        }
    }
    c * 1.1
}
