//! A stretch of a front line in a wet, mild spring of the last war: churned mud with
//! craters that hold water, a trench lined with boards, sandbags and wire.
//!
//! Sizes are from field manuals from memory, not measured: a fire trench about
//! 1.6 m deep and 0.7 m wide at its floor, bags of 0.6 by 0.3 by 0.13 m.

use crate::beast::GRASS;
use crate::macaw::{hash, noise, tube};
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{corner, sheet, smooth};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

const MUD: u16 = 61;
const WATER: u16 = 62;
const BOARD: u16 = 63;
const SACK: u16 = 64;
const IRON: u16 = 65;
const RAIN: u16 = 66;

/// The seconds that have passed, for rings on the water.
static NOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
pub fn now(time: f32) {
    NOW.store(time.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// Where the drops of a drizzle are, and how far each falls while a picture is taken.
pub fn drops(eye: Vec3, to: Vec3, time: f32) -> impl Iterator<Item = (Vec3, Vec3)> {
    let mid = eye.lerp(to, 0.9);
    let fall = vec3(0.35, -4.6, 0.15);
    (0..9000).filter_map(move |i| {
        let own = i as f32;
        let h = 4.0;
        let turn = time * -fall.y / h + hash(own, 1.0);
        let k = turn.floor();
        let from = mid + vec3((hash(own, k + 2.0) - 0.5) * 6.0, 0.5 * h - h * turn.fract(), (hash(k + 7.0, own) - 0.5) * 6.0);
        (from.y >= ground(vec2(from.x, from.z)) && from.distance(eye) >= 0.35).then_some((from, from + fall * 0.013))
    })
}

/// Each drop drawn as long as it falls while a picture is taken.
pub fn rain(tris: &mut Vec<Tri>, eye: Vec3, to: Vec3, time: f32) {
    for (from, end) in drops(eye, to, time) {
        let n = (eye - from).normalize_or(Vec3::Z);
        let side = (end - from).cross(n).normalize_or(Vec3::X) * (0.00035 + 0.00035 * from.distance(eye));
        tris.push(Tri { c: [corner(from - side, n, Vec3::ONE), corner(from + side, n, Vec3::ONE), corner(end, n, Vec3::ONE)], kind: RAIN });
    }
}

/// Rings where drops have just fallen into it.
fn rings(p: Vec2) -> Vec3 {
    let time = f32::from_bits(NOW.load(std::sync::atomic::Ordering::Relaxed));
    if time <= 0.0 {
        return Vec3::ZERO;
    }
    let mut lean = Vec2::ZERO;
    let c = (p * 7.0).floor();
    for i in 0..9 {
        let q = c + vec2((i % 3) as f32 - 1.0, (i / 3) as f32 - 1.0);
        let t = time * 0.8 + hash(q.x, q.y + 3.0);
        let k = t.floor();
        let at = (q + vec2(hash(q.x + k, q.y), hash(q.y, q.x - k))) / 7.0;
        let v = p - at;
        let (r, far) = (v.length(), t.fract() * 0.20);
        let wave = ((r - far) * 620.0).sin() * (-((r - far) / 0.010).powi(2)).exp() * (1.0 - t.fract()).powi(2);
        lean += v.normalize_or(Vec2::X) * wave * 0.30;
    }
    vec3(lean.x, 0.0, lean.y)
}

/// How high water stands in the holes.
const LEVEL: f32 = -0.075;
const DEEP: f32 = 1.55;

/// How far beyond the middle of the trench, across it.
fn across(p: Vec2) -> f32 {
    // It runs in bays, so that no one can fire along it.
    let bay = 0.42 * (p.y * 0.62).sin().clamp(-0.6, 0.6) + 0.10 * noise(vec2(p.y * 0.7, 3.0));
    (p.x + 2.75 + bay) / 1.04
}

/// Where the trench is at `along`, this far beyond its middle.
fn beside(along: f32, off: f32) -> Vec2 {
    let mut x = -2.75 + off;
    for _ in 0..6 {
        x += off - across(vec2(x, along));
    }
    vec2(x, along)
}

const CRATERS: [[f32; 4]; 7] = [[2.9, 2.3, 1.15, 0.50], [3.4, -2.6, 0.85, 0.36], [-6.6, 1.8, 1.7, 0.75], [-7.4, -4.6, 2.3, 0.9], [-11.0, 3.0, 2.6, 1.0], [-6.2, 7.5, 1.6, 0.7], [1.2, 5.6, 1.4, 0.5]];

/// The shape of the land, without what is as small as a clod.
pub fn ground(p: Vec2) -> f32 {
    let d = across(p).abs();
    let mut h = 0.085 * noise(p * 0.55 + 2.0) + 0.035 * noise(p * 1.5 + 7.0) + 0.012 * noise(p * 4.2);
    for [x, z, r, deep] in CRATERS {
        let q = p.distance(vec2(x, z)) / r * (1.0 + 0.10 * noise(p * 1.7 + x));
        h -= deep * smooth(1.0, 0.15, q);
        h += 0.24 * deep * (-((q - 1.12) / 0.24).powi(2)).exp();
    }
    // What was dug out lies on both sides.
    let heap = (-((d - 1.50) / 0.42).powi(2)).exp() * (0.26 + 0.09 * noise(p * 1.3 + 5.0));
    let edge = d + 0.05 * noise(p * 2.4) + 0.025 * noise(p * 7.0);
    (h + heap) * smooth(0.55, 1.0, edge) - DEEP * smooth(0.94, 0.76, edge)
}

fn top(p: Vec2) -> f32 {
    let clod = noise(p * 9.0 + 1.0);
    let small = noise(p * 26.0);
    // Kneaded until it stands in ridges and sticks together in lumps.
    let q = p + vec2(noise(p * 6.0), noise(p * 6.0 + 31.0)) * 0.05;
    let ridge = |k: f32, o: f32| (1.0 - (1.9 * noise(q * k + o)).abs()).max(0.0).powi(2);
    let lump = smooth(0.12, 0.55, noise(q * 19.0 + 11.0)) * smooth(-0.2, 0.3, noise(p * 2.2 + 8.0));
    let churn = 0.030 * ridge(4.6, 3.0) + 0.017 * ridge(11.0, 9.0) + 0.007 * ridge(27.0, 4.0) + 0.020 * lump;
    // Feet, hooves and wheels have been through it.
    let step = |k: f32| {
        let q = p * 2.6 + vec2(k * 7.3, k * 3.1) + vec2(noise(p * 8.0 + k), noise(p * 8.0 - k)) * 0.16;
        let c = q.floor();
        let o = vec2(hash(c.x + k, c.y), hash(c.y + 9.0, c.x - k)) * 0.5 + 0.25;
        let v = Vec2::from_angle(TAU * hash(c.x * 1.3, c.y + k)).rotate(q - c - o) / (vec2(0.30, 0.15) * (0.75 + 0.6 * hash(c.y - k, c.x * 2.1)));
        let r = v.length();
        if hash(c.x + 31.0, c.y - k) < 0.42 { (0.018 + 0.030 * hash(c.x, c.y + k)) * smooth(1.0, 0.7, r) - 0.012 * (-((r - 1.15) / 0.18).powi(2)).exp() } else { 0.0 }
    };
    let rut = [0.55f32, 1.95].iter().map(|x| (-(((p.x - 1.5 - x - 0.22 * (p.y * 0.35).sin()) / 0.09).powi(2))).exp()).sum::<f32>();
    ground(p) - 0.022 + churn + 0.016 * clod + 0.008 * small.abs() + 0.0035 * noise(p * 71.0) - step(1.0) - step(2.0) - 0.055 * rut * smooth(0.0, 0.4, 0.4 + noise(vec2(p.y * 0.5, 2.0)))
}

pub fn lay(tris: &mut Vec<Tri>, eye: Vec3, rng: &mut Rng) {
    let draft = std::env::var_os("DRAFT").is_some();
    let mid = vec2(0.2, -0.3);
    let far = |t: f32| (2.0 * t - 1.0).signum() * (2.0 * t - 1.0).abs().powf(2.0) * 42.0;
    let fine = if draft { 700 } else { 1700 };
    sheet(tris, MUD, fine, fine, |u, v| {
        let p = mid + vec2(far(u), far(v));
        let e = 0.003 + 0.003 * (p - mid).length();
        let lean = vec2(top(p + Vec2::X * e) - top(p - Vec2::X * e), top(p + Vec2::Y * e) - top(p - Vec2::Y * e)) / (2.0 * e);
        corner(vec3(p.x, top(p), p.y), vec3(-lean.x, 1.0, -lean.y).normalize(), Vec3::ONE)
    });
    // Water in the holes, and lower down in the trench.
    // One level everywhere, but not over the trench, which has drained itself.
    let mut pools = Vec::new();
    sheet(&mut pools, WATER, 220, 220, |u, v| {
        let p = vec2(-38.0 + 50.0 * u, -25.0 + 50.0 * v);
        corner(vec3(p.x, LEVEL - 0.030 * smooth(5.0, 2.0, p.length()), p.y), Vec3::Y, Vec3::ONE)
    });
    pools.retain(|t| t.c.iter().all(|c| across(vec2(c.p.x, c.p.z)).abs() > 1.08));
    tris.extend(pools);
    for i in 0..60 {
        let z = -20.0 + i as f32 * 0.7;
        sheet(tris, WATER, 1, 1, |u, v| {
            let q = beside(z + 0.7 * v, (u - 0.5) * 1.8);
            corner(vec3(q.x, -DEEP + 0.10, q.y), Vec3::Y, Vec3::ONE)
        });
    }
    boards(tris, rng);
    sacks(tris, rng);
    wire(tris, rng);
    // Straw, splinters and last year's grass.
    for _ in 0..if draft { 6000 } else { 16000 } {
        let (r, a) = (0.6 + 9.0 * rng.next().powf(0.8), rng.next() * TAU);
        let p = mid + vec2(a.cos(), a.sin()) * r;
        if noise(p * 0.9 + 4.0) + 0.5 * noise(p * 3.0) < 0.12 || across(p).abs() < 0.9 || top(p) < LEVEL {
            continue;
        }
        let way = Vec2::from_angle(rng.next() * TAU);
        let stands = rng.next() < 0.35;
        let long = 0.05 + 0.10 * rng.next();
        let side = vec3(-way.y, 0.0, way.x) * 0.0014;
        let root = vec3(p.x, top(p) - 0.003, p.y);
        let tip = if stands { root + vec3(way.x * 0.35, 0.9, way.y * 0.35) * long } else { let q = p + way * long; vec3(q.x, top(q) + 0.004, q.y) };
        let hue = vec3(0.150, 0.115, 0.062) * (0.35 + 0.7 * rng.next());
        let n = (eye - root).normalize_or(Vec3::Y).lerp(Vec3::Y, 0.6).normalize();
        tris.push(Tri { c: [corner(root - side, n, hue), corner(root + side, n, hue), corner(tip, n, hue)], kind: GRASS });
    }
}

/// A sawn board, never quite straight: from `a` to `b`, its wide side facing `face`.
fn board(tris: &mut Vec<Tri>, a: Vec3, b: Vec3, face: Vec3, [wide, thick]: [f32; 2], own: f32) {
    let along = (b - a).normalize();
    let up = face.cross(along).normalize();
    let hue = vec3(0.105, 0.080, 0.056) * (0.7 + 0.6 * hash(own, 3.0));
    let long = a.distance(b);
    let at = |t: f32, w: f32, d: f32| {
        let bow = 0.012 * (t * 3.1 + own).sin() + 0.006 * noise(vec2(t * 6.0, own));
        let edge = 0.006 * noise(vec2(t * 9.0, own + w.signum() * 5.0));
        a.lerp(b, t) + face.normalize() * (d * thick * 0.5 + bow) + up * (w * (wide * 0.5 + edge))
    };
    for (w0, d0, w1, d1) in [(-1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0, -1.0), (1.0, -1.0, -1.0, -1.0), (-1.0, -1.0, -1.0, 1.0)] {
        let n = (face.normalize() * (d0 + d1) + up * (w0 + w1)).normalize();
        sheet(tris, BOARD, 1, 24, |u, v| Corner { p: at(v, w0 + (w1 - w0) * u, d0 + (d1 - d0) * u), n, colour: hue, uv: vec2(v * long + own * 3.0, (w0 + (w1 - w0) * u) * wide * 0.5) });
    }
    for t in [0.0, 1.0] {
        sheet(tris, BOARD, 1, 1, |u, v| Corner { p: at(t, 2.0 * u - 1.0, 2.0 * v - 1.0), n: along * (2.0 * t - 1.0), colour: hue * 1.2, uv: vec2(u, v) * 0.03 });
    }
}

fn boards(tris: &mut Vec<Tri>, rng: &mut Rng) {
    let mut own = 0.0;
    for side in [-1.0f32, 1.0] {
        for i in 0..10 {
            let z = -7.0 + 1.55 * i as f32;
            for k in 0..7 {
                own += 1.0;
                if rng.next() < 0.07 {
                    continue;
                }
                let y = -DEEP + 0.16 + 0.205 * k as f32 + 0.02 * (rng.next() - 0.5);
                let slip = 0.10 * (rng.next() - 0.5);
                let [a, b] = [z - 0.80, z + 0.80].map(|z| {
                    let q = beside(z + slip, side * (0.655 + 0.022 * k as f32));
                    vec3(q.x, y + 0.03 * (rng.next() - 0.5), q.y)
                });
                board(tris, a, b, Vec3::X * -side, [0.185, 0.026], own);
            }
            // A post in front of every joint.
            own += 1.0;
            let q = beside(z - 0.76, side * 0.60);
            let lean = 0.055 * side + 0.05 * (rng.next() - 0.5);
            let a = vec3(q.x, -DEEP - 0.1, q.y);
            let way: Vec<Vec3> = (0..=6).map(|j| a + vec3(lean * j as f32 / 6.0 * 2.0 + 0.012 * noise(vec2(j as f32, own)), j as f32 * 0.29, 0.02 * noise(vec2(own, j as f32)))).collect();
            tube(tris, BOARD, &way, |t| 0.046 - 0.006 * t, 12, 24);
        }
    }
    // Broken ones that lie about.
    for (x, z, turn, long) in [(1.9f32, 1.25f32, 0.5f32, 1.1f32), (2.35, -1.55, 2.2, 0.7), (-1.25, 2.4, 1.2, 1.4), (-4.6, -1.2, 0.3, 1.6)] {
        own += 1.0;
        let d = Vec2::from_angle(turn) * 0.5 * long;
        let [a, b] = [vec2(x, z) - d, vec2(x, z) + d].map(|q| vec3(q.x, ground(q) + 0.022, q.y));
        board(tris, a, b, Vec3::Y + 0.1 * Vec3::X, [0.16, 0.026], own);
    }
}

fn sacks(tris: &mut Vec<Tri>, rng: &mut Rng) {
    for side in [-1.0f32, 1.0] {
        // Fewer on the side of the horse, where some have been knocked down.
        let rows = if side < 0.0 { 3 } else { 1 };
        for row in 0..rows {
            for i in 0..25 {
                let z = -6.4 + 0.53 * (i as f32 + 0.5 * (row % 2) as f32) + 0.05 * (rng.next() - 0.5);
                if rng.next() < if side > 0.0 { 0.35 } else if row == 2 { 0.3 } else { 0.0 } {
                    continue;
                }
                let q = beside(z, side * (1.14 + 0.03 * row as f32 + 0.05 * (rng.next() - 0.5)));
                let turn = Quat::from_rotation_y(0.18 * (rng.next() - 0.5) + (across(q + Vec2::Y * 0.1) - across(q - Vec2::Y * 0.1)) * 2.0) * Quat::from_rotation_x(0.12 * (rng.next() - 0.5));
                let at = vec3(q.x, ground(q) + 0.055 + 0.108 * row as f32, q.y);
                sack(tris, at, turn, rng.next() * 90.0);
            }
        }
    }
}

fn sack(tris: &mut Vec<Tri>, at: Vec3, turn: Quat, own: f32) {
    let hue = vec3(0.105, 0.080, 0.050) * (0.60 + 0.6 * hash(own, 1.0));
    let size = vec3(0.165, 0.066, 0.300) * (0.94 + 0.12 * hash(own, 2.0));
    let shape = |u: f32, v: f32| {
        let (a, t) = (u * TAU, 2.0 * v - 1.0);
        // Half full of earth and beaten flat, with loose cloth at both ends.
        let full = (1.0 - t.abs().powf(5.0)).max(0.0).powf(0.42);
        let full = full * (1.0 - 0.50 * smooth(0.74, 0.90, t)) + 0.20 * smooth(0.92, 1.0, t);
        let sq = |x: f32| x.signum() * x.abs().powf(0.52);
        let (c, d) = (a.cos(), a.sin());
        let sag = 1.0 + 0.13 * noise(vec2(c * 1.4 + own, t * 2.2 + d)) + 0.07 * noise(vec2(d * 3.0 + own, t * 5.0 + c));
        // Creases run from the ends into the bag, and across where it bends.
        let ends = smooth(0.25, 0.85, t.abs());
        let long = (1.0 - (2.2 * noise(vec2(a * 2.6 + own, t * 1.3))).abs()).max(0.0).powi(2);
        let wide = (1.0 - (2.4 * noise(vec2(t * 6.5 + 0.8 * d + own, c * 1.2))).abs()).max(0.0).powi(3);
        let crease = 1.0 - 0.11 * ends * long - 0.06 * (1.0 - ends) * wide;
        // The seam stands out along one side.
        let seam = 0.007 * (-((a - PI) / 0.05).powi(2)).exp() * smooth(1.0, 0.9, t.abs());
        let bend = -0.012 * t * t + 0.010 * noise(vec2(t * 1.6, own + 4.0));
        at + turn * (vec3(sq(c) * full * sag * crease, sq(d) * full * sag * crease, t) * size + vec3(-seam, bend, 0.0))
    };
    sheet(tris, SACK, 110, 90, |u, v| Corner { p: shape(u, v), n: crate::bent(|a, b| shape(a, b.clamp(0.004, 0.996)), u, v.clamp(0.01, 0.99)) * -1.0, colour: hue, uv: vec2(u * 0.72, v * 0.62) });
}

fn wire(tris: &mut Vec<Tri>, rng: &mut Rng) {
    let posts: Vec<Vec3> = (0..9)
        .map(|i| {
            let q = beside(-9.0 + 2.3 * i as f32 + 0.6 * rng.next(), -3.6 - 0.9 * (i % 2) as f32 - 0.4 * rng.next());
            let foot = vec3(q.x, ground(q), q.y);
            let lean = vec3(0.34 * (rng.next() - 0.5), 1.05, 0.34 * (rng.next() - 0.5));
            let way: Vec<Vec3> = (0..=8).map(|j| foot + lean * (j as f32 / 8.0 * 1.15 - 0.12) + Vec3::X * 0.010 * noise(vec2(j as f32 * 0.8, i as f32))).collect();
            tube(tris, BOARD, &way, |t| 0.040 - 0.008 * t, 10, 30);
            foot + lean
        })
        .collect();
    for i in 0..posts.len() - 1 {
        for k in 0..4 {
            let (a, b) = (posts[i] - Vec3::Y * 0.27 * k as f32, posts[i + 1] - Vec3::Y * 0.27 * ((k + i) % 4) as f32);
            let sag = 0.10 + 0.22 * rng.next();
            let own = rng.next() * 50.0;
            let at = |t: f32| a.lerp(b, t) - Vec3::Y * sag * 4.0 * t * (1.0 - t) + vec3(noise(vec2(t * 7.0, own)), noise(vec2(own, t * 9.0)), 0.0) * 0.03;
            let way: Vec<Vec3> = (0..=30).map(|j| at(j as f32 / 30.0)).collect();
            tube(tris, IRON, &way, |_| 0.0016, 5, 60);
            for j in 1..24 {
                let c = at(j as f32 / 24.0);
                for s in 0..2 {
                    let d = vec3(hash(own + j as f32, s as f32) - 0.5, hash(s as f32 + 3.0, own - j as f32) - 0.5, hash(own * 2.0, j as f32) - 0.5).normalize() * 0.020;
                    tube(tris, IRON, &[c - d, c, c + d], |t| 0.0013 * (1.0 - (2.0 * t - 1.0).abs() * 0.8), 4, 4);
                }
            }
        }
    }
}

pub const FOG: Vec3 = vec3(0.60, 0.62, 0.64);

/// What is seen of anything this far off through the drizzle: chance decides,
/// ray by ray, whether the haze was in the way.
pub fn hidden(p: Vec3, eye: Vec3) -> bool {
    let far = p.distance(eye);
    let luck = (p.x * 7919.7 + p.y * 5171.3 + p.z * 6733.1).sin() * 43758.547;
    far > 9.0 && luck - luck.floor() > (-(far - 9.0) / 110.0).exp()
}

pub fn matter(kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
    let flat = Matter { colour: c.colour, through: Vec3::ZERO, rough: 0.8, gloss: 0.02, n: c.n, film: Vec2::ZERO };
    let p = vec2(c.p.x, c.p.z);
    Some(match kind {
        MUD => {
            // Wet through: darker and shinier the lower it lies.
            let wet = smooth(0.34, 0.02, c.p.y - 0.06 * noise(p * 2.1) - 0.04 * noise(p * 6.0));
            let close = smooth(0.004, 0.0008, fine);
            let grain = vec3(noise(p * 330.0), 0.0, noise(p * 330.0 + 40.0)) * 0.30 * close + vec3(noise(p * 95.0), 0.0, noise(p * 95.0 + 17.0)) * 0.20;
            let dry = vec3(0.046, 0.0315, 0.0200) * (1.0 + 0.30 * noise(p * 2.3) + 0.28 * noise(p * 17.0) + 0.20 * noise(p * 61.0));
            // The walls of the trench are too steep to shine: water runs off them.
            let steep = across(p).abs();
            if steep < 1.06 && c.p.y < 0.10 && c.p.y > -DEEP + 0.1 {
                let side = vec3(-across(p).signum(), 0.25, 0.0) + grain;
                return Some(Matter { colour: dry * 0.8, rough: 0.95, gloss: 0.004, n: side.normalize(), ..flat });
            }
// Only where water stands in it does it shine; the rest is a dull film.
            let film = wet * smooth(-0.25, 0.45, noise(p * 3.3 + 50.0) + 0.6 * noise(p * 12.0) + 0.3 * noise(p * 47.0) + 0.5 * (wet - 0.6));
            Matter { colour: dry * (1.35 - 0.75 * wet), rough: 0.80 - 0.26 * wet - 0.26 * film, gloss: 0.012 + 0.018 * film, n: (c.n + grain * (1.3 - 0.8 * film)).normalize(), ..flat }
        }
        WATER => {
            let ring = vec3(noise(p * 23.0), 0.0, noise(p * 23.0 + 9.0)) * 0.010 + rings(p);
            Matter { colour: vec3(0.024, 0.017, 0.011), rough: 0.03, gloss: 0.022, n: (Vec3::Y + ring).normalize(), ..flat }
        }
        BOARD => {
            let own = if c.colour == Vec3::ZERO { vec3(0.080, 0.060, 0.042) } else { c.colour } * 0.62;
            let grain = noise(c.uv * vec2(5.0, 210.0)) + 0.6 * noise(c.uv * vec2(11.0, 520.0));
            let mud = smooth(-0.6, 0.7, noise(vec2(c.p.x + c.p.y, c.p.z) * 5.0) + 0.35 * noise(vec2(c.p.x - c.p.y, c.p.z) * 83.0) + 0.5 * noise(vec2(c.p.x - c.p.y, c.p.z) * 21.0));
            Matter { colour: (own * (1.0 + 0.35 * grain)).lerp(vec3(0.034, 0.024, 0.0155), 0.92 * mud), rough: 0.50, gloss: 0.025, ..flat }
        }
        SACK => {
            let q = c.uv * 520.0;
            let weave = (q.x.sin() * q.y.sin()) * smooth(0.0016, 0.0005, fine) + 0.6 * noise(c.uv * vec2(420.0, 60.0)) + 0.6 * noise(c.uv * vec2(60.0, 420.0));
            let mud = smooth(-0.9, 0.25, noise(vec2(c.p.x + 0.7 * c.p.y, c.p.z) * 6.0) + 0.5 * noise(vec2(c.p.x - c.p.y, c.p.z) * 27.0));
            let side = c.n.any_orthonormal_vector();
            Matter { colour: (c.colour * (1.0 + 0.30 * weave)).lerp(vec3(0.036, 0.025, 0.016), 0.93 * mud), n: (c.n + side * 0.25 * weave).normalize(), rough: 0.85, gloss: 0.012, ..flat }
        }
        RAIN => {
            // Clear: only some of the rays meet it.
            let luck = (c.p.x * 9719.7 + c.p.y * 6171.3 + c.p.z * 7733.1).sin() * 43758.547;
            if luck - luck.floor() > 0.20 {
                return None;
            }
            Matter { colour: Vec3::splat(0.70), through: Vec3::splat(0.55), rough: 0.5, ..flat }
        }
        IRON => Matter { colour: vec3(0.085, 0.045, 0.028), rough: 0.6, gloss: 0.03, ..flat },
        _ => return None,
    })
}
