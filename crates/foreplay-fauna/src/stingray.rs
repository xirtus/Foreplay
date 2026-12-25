//! The southern stingray, on the plan of the bat ray: a flat rhombus that
//! ripples along its edges, eyes on its back, a row of thorns down its spine
//! and a sting half way along the whip. Measured on photographs from above
//! (iNaturalist, looked at only). One unit is the width of its disc.

use crate::batray::{Goes, Kind, lidded};
use crate::coat::smooth;
use crate::garibaldi::{along as level, noise};
use crate::shape::{both, cut, egg, join, limb};
use crate::swim::Stroke;
use bevy_math::{Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use foreplay_motion::animal::fins;
use std::f32::consts::TAU;

/// Front and rear edge of the disc, by the way out from its middle.
const LEAD: &[[f32; 2]] = &[
    [0.0, -0.007],
    [0.02, 0.003],
    [0.05, 0.021],
    [0.10, 0.055],
    [0.16, 0.100],
    [0.25, 0.170],
    [0.35, 0.246],
    [0.43, 0.306],
    [0.47, 0.338],
    [0.49, 0.360],
    [0.50, 0.388],
];
const TRAIL: &[[f32; 2]] = &[
    [0.0, 0.800],
    [0.045, 0.803],
    [0.072, 0.842],
    [0.10, 0.850],
    [0.16, 0.824],
    [0.22, 0.785],
    [0.28, 0.733],
    [0.34, 0.664],
    [0.40, 0.576],
    [0.45, 0.490],
    [0.48, 0.432],
    [0.495, 0.402],
    [0.50, 0.392],
];
const LOOK: Vec3 = vec3(0.260, 0.0455, 0.0955);
const BALL: f32 = 0.0128;
/// The hole it breathes in through, close behind the eye.
const HOLE: [Vec3; 2] = [vec3(0.301, 0.0440, 0.1000), vec3(0.332, 0.0370, 0.0980)];

pub static STINGRAY: Kind = Kind {
    wide: 1_100.0,
    mid: vec3(0.44, 0.008, 0.0),
    hinge: 0.44,
    folds: [0.150, 0.245, 0.335, 0.420],
    joints: [0.86, 1.02, 1.22, 1.46, 1.72, 2.00],
    tail: [0.885, 0.840],
    who: AnimalEye::BatRay,
    look: LOOK,
    ball: BALL,
    clear: 0.76,
    gaze: vec3(-0.15, 0.45, 1.0),
    edges,
    lift,
    far,
    hide,
    bounds: [vec3(-0.03, -0.09, -0.52), vec3(1.12, 0.10, 0.52)],
    whip,
    thick,
    cord: vec3(0.050, 0.043, 0.034),
    rough: 0.44,
    sting: Some([
        vec3(1.250, 0.026, 0.0),
        vec3(1.310, 0.034, 0.002),
        vec3(1.375, 0.036, 0.004),
    ]),
    stroke: Stroke {
        fast: 1.8,
        slow: 0.45,
        rate: 1.0,
        sweep: 0.0,
        lag: 0.0,
        row: 0.0,
        turn: 1.1,
        rises: false,
    },
    goes: Goes::Rim(
        &fins::STINGRAY,
        [0.10, 0.19, 0.28, 0.37, 0.46, 0.55, 0.64, 0.73, 0.82],
    ),
};

fn edges(s: f32) -> [f32; 2] {
    [level(LEAD, s), level(TRAIL, s)]
}

/// Height of the disc: raised by `up`, waves run back along its edge.
fn lift(x: f32, s: f32, up: f32) -> f32 {
    let rim = smooth(0.10, 0.50, s + 0.36 * (x - 0.44).max(0.0));
    let wave = (TAU * (x * 1.55 + 0.05)).sin();
    up * (0.10 * s * s + 0.046 * rim * rim * wave)
        + 0.004 * (s * 26.0 - x * 9.0).sin() * smooth(0.22, 0.45, s)
}

fn wing(m: Vec3, up: f32, rim: f32) -> f32 {
    let s = m.z.min(0.5);
    let [a, b] = edges(s);
    let q = (m.y - lift(m.x, s, up)).abs();
    let u = ((m.x - a) / (b - a).max(0.004)).clamp(0.0, 1.0);
    let thick = 0.031 * (1.0 - s / 0.5).max(0.0).powf(0.80) + 0.0030;
    // The front edge is thin too: it lies on the sand.
    let h = (thick * 1.9 * u.powf(0.72) * (1.0 - u).powf(0.70)).max(rim);
    // Head and trunk stand up from the disc; the belly is nearly flat.
    let trunk = smooth(0.05, 0.30, m.x) * smooth(0.88, 0.50, m.x);
    let ridge = 0.6 * (-(m.z / 0.090).powi(2)).exp() + 0.4 * (-(m.z / 0.034).powi(2)).exp();
    let above = smooth(-0.006, 0.006, m.y - lift(m.x, s, up));
    let h = h + 0.052 * trunk * ridge * above;
    let out = (a - m.x).max(m.x - b).max(m.z - 0.5);
    let steep = 1.0 / (1.0 + (0.75 * up).powi(2)).sqrt();
    if out > 0.0 {
        0.75 * vec2(out, (q - 0.85 * rim).max(0.0) * steep).length()
    } else {
        0.72 * (q - h) * steep
    }
}

/// How far from a gill slit on the belly, along the body, and how much of one
/// is there.
fn slits(m: Vec3) -> (f32, f32) {
    let k = ((m.x - 0.352) / 0.029).round().clamp(0.0, 4.0);
    let t = (m.z - 0.088 + 0.0045 * k) / 0.026;
    let line = 0.352 + 0.029 * k + 0.005 * t * t;
    (m.x - line, smooth(-0.1, 0.2, t) * smooth(1.1, 0.8, t))
}

/// The small mouth under its head, a bow.
fn mouth(m: Vec3) -> f32 {
    let line = 0.182 - 1.6 * m.z * m.z;
    vec2(m.x - line, (m.z - 0.044).max(0.0)).length()
}

fn far(p: Vec3, up: f32, rim: f32) -> f32 {
    let m = both(p);
    let mut d = wing(m, up, rim);
    // The eyes stand on two knolls.
    d = join(
        d,
        egg(m - vec3(0.280, 0.034, 0.080), vec3(0.050, 0.0250, 0.0240)),
        0.030,
    );
    d = cut(d, limb(m, HOLE[0], HOLE[1], 0.0130, 0.0095), 0.010);
    // A flap closes the front of the hole and leaves a slit behind it.
    let mid = 0.5 * (HOLE[0] + HOLE[1]) + vec3(-0.0050, -0.0035, 0.0010);
    d = join(d, egg(m - mid, vec3(0.0165, 0.0095, 0.0130)), 0.006);
    d = lidded(d, m, &STINGRAY, rim);
    // Belly fins behind the disc, and the thick root of the tail.
    d = join(
        d,
        egg(m - vec3(0.858, 0.000, 0.066), vec3(0.052, 0.0060, 0.0480)),
        0.010,
    );
    d = join(
        d,
        limb(
            p,
            vec3(0.70, 0.012, 0.0),
            vec3(1.09, 0.017, 0.0),
            0.0360,
            0.0160,
        ),
        0.030,
    );
    // Thorns in a loose row.
    if m.z < 0.02 && (0.36..1.06).contains(&p.x) {
        let k = (p.x * 62.0).floor();
        let luck = noise(vec2(k * 3.7, 2.0));
        if luck > -0.45 {
            let x = (k + 0.5 + 0.3 * noise(vec2(k * 1.9, 8.0))) / 62.0;
            let off = vec2(p.x - x, p.z - 0.0016 * luck).length();
            d -= 0.0040 * (0.8 + 0.4 * luck) * smooth(0.0042, 0.0, off) * smooth(0.0, 0.02, p.y);
        }
    }
    if p.y < 0.0 {
        let (off, there) = slits(m);
        d += 0.0022 * there * smooth(0.0045, 0.0, off.abs());
        d += 0.0050 * smooth(0.0060, 0.0010, mouth(m));
    }
    d
}

/// Colour of its hide: olive brown, clouded and finely grained, its rim blue
/// grey; white below.
fn hide(p: Vec3, up: f32) -> Vec3 {
    let m = both(p);
    let s = m.z.min(0.5);
    let [a, b] = edges(s);
    let q = vec2(p.x, p.z);
    let blot = noise(q * 7.0) + 0.6 * noise(q * 19.0) + 0.4 * noise(q * 47.0);
    let grain = noise(q * 190.0) + 0.7 * noise(q * 410.0);
    let edge = (m.x - a).min(b - m.x).min(1.1 * (0.5 - m.z));
    // No rim where the tail grows out of it.
    let edge = edge + 0.10 * smooth(0.070, 0.050, m.z) * smooth(0.55, 0.70, m.x);
    let rim = smooth(0.085, 0.012, edge + 0.010 * blot);
    let mut c = vec3(0.112, 0.092, 0.066) * (1.0 + 0.16 * blot);
    // The dark grain is dense over the muscles, rare on spine and rim.
    let dense = smooth(0.02, 0.10, m.z) * (1.0 - rim) * (0.55 + 0.45 * smooth(-0.3, 0.6, blot));
    c = c.lerp(
        vec3(0.036, 0.029, 0.023),
        0.42 * dense * smooth(0.05, 0.75, grain),
    );
    c = c.lerp(
        vec3(0.165, 0.145, 0.108),
        0.35 * smooth(0.6, 1.2, -grain) * (1.0 - rim),
    );
    c = c.lerp(vec3(0.058, 0.060, 0.070) * (1.0 + 0.10 * grain), 0.80 * rim);
    c = c.lerp(vec3(0.026, 0.026, 0.034), 0.70 * smooth(0.012, 0.003, edge));
    // Fine rays show in the rim.
    let ray = noise(vec2((m.z - 0.02).atan2(m.x - 0.46) * 95.0, 3.0));
    c *= 1.0 + 0.10 * rim * ray;
    // A pale mark on its brow, dusk round the eyes.
    let brow = vec2((m.x - 0.150) / 0.030, m.z / 0.022).length() + 0.3 * noise(q * 60.0);
    c = c.lerp(vec3(0.24, 0.225, 0.20), 0.45 * smooth(1.2, 0.3, brow));
    let round = vec2((m.x - 0.292) / 0.062, (m.z - 0.088) / 0.034).length() + 0.15 * blot;
    c = c.lerp(vec3(0.030, 0.027, 0.026), 0.62 * smooth(1.25, 0.55, round));
    let hole = limb(m, HOLE[0], HOLE[1], 0.0112, 0.0080);
    c = c.lerp(vec3(0.020, 0.013, 0.012), smooth(0.0035, -0.001, hole));
    let mid = 0.5 * (HOLE[0] + HOLE[1]) + vec3(-0.0050, -0.0035, 0.0010);
    let door = egg(m - mid, vec3(0.0165, 0.0095, 0.0130));
    c = c.lerp(vec3(0.050, 0.041, 0.036), smooth(0.0012, -0.0002, door));
    // Pale from the eye down to its snout.
    let blaze = vec2((m.x - 0.236) / 0.026, (m.z - 0.118) / 0.022).length() + 0.20 * blot;
    c = c.lerp(vec3(0.255, 0.225, 0.195), 0.38 * smooth(1.1, 0.35, blaze));
    let lid = (m - LOOK).length() / BALL;
    c = c.lerp(vec3(0.016, 0.014, 0.014), 0.85 * smooth(1.65, 1.22, lid));
    // Pale behind the hole, where the flap folds.
    let flap = limb(
        m,
        HOLE[0] + Vec3::Z * 0.015,
        HOLE[1] + Vec3::Z * 0.013,
        0.003,
        0.002,
    );
    c = c.lerp(vec3(0.26, 0.25, 0.23), 0.55 * smooth(0.004, 0.0, flap));
    if m.z < 0.007 && p.y > 0.0 && (0.36..1.06).contains(&p.x) {
        let k = (p.x * 62.0).floor();
        let x = (k + 0.5 + 0.3 * noise(vec2(k * 1.9, 8.0))) / 62.0;
        let off = vec2(p.x - x, p.z - 0.0016 * noise(vec2(k * 3.7, 2.0))).length();
        if noise(vec2(k * 3.7, 2.0)) > -0.45 {
            c = c.lerp(vec3(0.030, 0.028, 0.030), 0.7 * smooth(0.0075, 0.0040, off));
            c = c.lerp(vec3(0.28, 0.27, 0.25), 0.6 * smooth(0.0022, 0.0006, off));
        }
    }
    let below = vec3(0.64, 0.60, 0.555) * (1.0 + 0.05 * blot);
    let mut below = below.lerp(
        vec3(0.15, 0.12, 0.098),
        0.8 * smooth(0.050, 0.012, edge + 0.008 * blot),
    );
    let (off, there) = slits(m);
    below = below.lerp(
        vec3(0.10, 0.045, 0.040),
        there * smooth(0.0040, 0.0010, off.abs()),
    );
    below = below.lerp(vec3(0.16, 0.070, 0.062), smooth(0.0060, 0.0020, mouth(m)));
    let mid = lift(m.x, s, up) - 0.004;
    let on = smooth(0.0030, -0.0030, m.y - mid + 0.001 * noise(q * 60.0));
    // The tail is dark all round, a black keel under it.
    let tail = smooth(0.90, 1.00, p.x) * smooth(0.050, 0.035, m.z);
    c.lerp(below, on * (1.0 - tail))
}

fn whip(i: usize, n: usize, sway: f32) -> Vec3 {
    let t = i as f32 / n as f32;
    vec3(
        1.070 + 1.20 * t,
        0.017 + 0.055 * sway * t * t,
        0.110 * sway * t * (t * 3.6).sin(),
    )
}

fn thick(t: f32) -> f32 {
    0.0160 * (1.0 - t).powf(1.25) + 0.0012
}
