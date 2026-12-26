//! A green turtle, about a metre of shell: a horny back of five middle and
//! four pairs of side shields in a ring of small ones, each with rays of
//! brown, amber and cream; a scaled head with a beak; long wings of fore
//! flippers and short rear ones that steer.
//!
//! Plan and pattern are measured on photographs of living green turtles
//! (iNaturalist); the count and order of the shields follow the books. One
//! unit is the length of the shell: x runs back from its front edge, y up,
//! z to the side.

use crate::coat::smooth;
use crate::flesh::Body;
use crate::gait::{Effort, Pose};
use crate::garibaldi::{along, noise};
use crate::lids::Orbit;
use crate::sight::Lids;
use crate::swim::{Stroke, Swimmer};
use crate::wing::{Clay, Held};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use foreplay_motion::animal::fins::{self, Oar, Ride};
use std::f32::consts::{PI, TAU};

/// Length of the shell in millimetres.
pub const LONG: f32 = 980.0;

const CREAM: Vec3 = vec3(0.600, 0.505, 0.320);
const PALE: Vec3 = vec3(0.640, 0.560, 0.390);

/// The edge of the shell from the front over the left side to the back.
const EDGE: [Vec2; 15] = [
    vec2(0.014, 0.0),
    vec2(0.004, 0.055),
    vec2(0.004, 0.118),
    vec2(0.032, 0.196),
    vec2(0.088, 0.278),
    vec2(0.172, 0.343),
    vec2(0.285, 0.386),
    vec2(0.420, 0.400),
    vec2(0.555, 0.386),
    vec2(0.680, 0.345),
    vec2(0.790, 0.277),
    vec2(0.880, 0.192),
    vec2(0.945, 0.110),
    vec2(0.985, 0.050),
    vec2(1.000, 0.0),
];
const MIDDLE: f32 = 0.46;
const TOP: &[[f32; 2]] = &[
    [0.0, 0.040],
    [0.05, 0.078],
    [0.14, 0.138],
    [0.27, 0.186],
    [0.42, 0.200],
    [0.58, 0.178],
    [0.74, 0.128],
    [0.88, 0.064],
    [1.0, 0.006],
];
const RIM: &[[f32; 2]] = &[
    [0.0, 0.036],
    [0.10, 0.010],
    [0.25, -0.022],
    [0.45, -0.034],
    [0.70, -0.022],
    [0.90, -0.004],
    [1.0, 0.0],
];
const PLATE: &[[f32; 2]] = &[
    [0.0, -0.040],
    [0.06, -0.085],
    [0.15, -0.122],
    [0.30, -0.145],
    [0.50, -0.146],
    [0.70, -0.126],
    [0.85, -0.086],
    [1.0, -0.020],
];
/// Half the width of the middle row of shields: narrow where two of them
/// meet, wide where two side shields meet at them.
const ROW: &[[f32; 2]] = &[
    [0.0, 0.130],
    [0.075, 0.118],
    [0.235, 0.066],
    [0.330, 0.128],
    [0.420, 0.068],
    [0.510, 0.126],
    [0.600, 0.064],
    [0.682, 0.108],
    [0.765, 0.052],
    [0.850, 0.082],
    [0.940, 0.060],
    [1.0, 0.050],
];
const ACROSS: [f32; 4] = [0.235, 0.420, 0.600, 0.765];
const SIDES: [f32; 3] = [0.330, 0.510, 0.682];

/// A smooth curve through all of its points.
fn curve(points: &[Vec2], t: f32) -> Vec2 {
    let n = points.len() - 1;
    let x = t.clamp(0.0, 1.0) * n as f32;
    let i = (x as usize).min(n - 1);
    let t = x - i as f32;
    let at = |k: isize| points[(i as isize + k).clamp(0, n as isize) as usize];
    let (a, b, c, d) = (at(-1), at(0), at(1), at(2));
    let (m, k) = ((c - a) * 0.5, (d - b) * 0.5);
    let (t2, t3) = (t * t, t * t * t);
    b * (2.0 * t3 - 3.0 * t2 + 1.0)
        + m * (t3 - 2.0 * t2 + t)
        + c * (3.0 * t2 - 2.0 * t3)
        + k * (t3 - t2)
}

fn luck(a: f32, b: f32) -> f32 {
    ((a * 127.1 + b * 311.7).sin() * 43758.547).rem_euclid(1.0)
}

/// The edge of the shell, `t` from the front 0 to the back 1.
#[must_use]
pub fn edge(t: f32) -> Vec2 {
    curve(&EDGE, t)
}

/// Where in the ring of small shields a place of the edge is: 0 to 1 is half
/// the front one, then eleven and the last.
fn ring(t: f32) -> f32 {
    if t < 0.075 {
        t / 0.075
    } else {
        1.0 + (t - 0.075) / 0.925 * 12.0
    }
}

/// One shield: how far its seam is, a number of its own, and the place seen
/// from where it grows: an angle and how far.
struct Shield {
    seam: f32,
    own: f32,
    angle: f32,
    far: f32,
}

fn shield(t: f32, r: f32) -> Shield {
    let o = edge(t);
    let centre = vec2(MIDDLE, 0.0);
    let arm = o.distance(centre);
    let q = centre + (o - centre) * r;
    // A seam is never ruled straight.
    let q = q + 0.0024 * vec2(noise(q * 34.0), noise(q * 34.0 + 9.0));
    let within = (1.0 - r) * arm;
    let deep = 0.070 + 0.006 * noise(vec2(t * 20.0, 3.0));
    let seen = |seam: f32, own: f32, from: Vec2| {
        let d = q - from;
        Shield {
            seam,
            own,
            angle: d.y.atan2(d.x),
            far: d.length(),
        }
    };
    let row = along(ROW, q.x);
    let slope = (along(ROW, q.x + 0.004) - along(ROW, q.x - 0.004)) / 0.008;
    let to_row = (q.y - row).abs() / (1.0 + slope * slope).sqrt();
    if within < deep {
        let k = ring(t);
        let beside = (k - k.round()).abs() * if k < 1.0 { 0.055 } else { 0.104 };
        let beside = if k < 0.5 { 1.0 } else { beside };
        let own = k.floor();
        let from = edge(if k < 1.0 {
            0.0
        } else {
            (own - 1.0 + 0.85) / 12.0 * 0.925 + 0.075
        });
        return seen(beside.min(deep - within), 20.0 + own, from);
    }
    let seam = to_row.min(within - deep);
    if q.y < row {
        let k = ACROSS.iter().filter(|&&x| q.x > x).count();
        let near = ACROSS.iter().fold(9.0f32, |a, x| a.min((q.x - x).abs()));
        let ends = [0.07, 0.235, 0.420, 0.600, 0.765, 0.94];
        let from = vec2(ends[k] + 0.80 * (ends[k + 1] - ends[k]), 0.0);
        return seen(seam.min(near), k as f32, from);
    }
    let line = |k: usize| SIDES[k] + 0.10 * (q.y - 0.12) + 0.16 * (q.y - 0.12).powi(2);
    let k = (0..3).filter(|&k| q.x > line(k)).count();
    let near = (0..3).fold(9.0f32, |a, k| a.min((q.x - line(k)).abs()));
    let from = [
        vec2(0.262, 0.115),
        vec2(0.452, 0.105),
        vec2(0.632, 0.100),
        vec2(0.790, 0.085),
    ][k];
    seen(seam.min(near), 10.0 + k as f32, from)
}

/// The back of the shell: `t` along its edge from the front 0 to the back 1,
/// `r` from its middle 0 to the edge 1.
#[must_use]
pub fn back(t: f32, r: f32, side: f32) -> (Vec3, Vec3) {
    let o = edge(t);
    let q = vec2(MIDDLE, 0.0).lerp(o, r);
    let s = shield(t, r);
    let f = (1.0 - r.powf(2.5)).max(0.0).powf(0.72);
    let rim = along(RIM, o.x);
    let mut y = rim + (along(TOP, q.x) - rim) * f;
    // The ring stands out a little flatter than the dome.
    y -= 0.006 * smooth(0.78, 0.90, r) * smooth(1.0, 0.93, r);
    // Each shield swells a little and its seam is a furrow.
    y += 0.0050 * smooth(0.0, 0.045, s.seam) - 0.0030 * smooth(0.0040, 0.0008, s.seam);
    y += 0.00016 * (s.far * 420.0).sin() * smooth(0.02, 0.05, s.far) * smooth(0.0, 0.02, s.seam);
    y += 0.0010 * noise(q * 60.0 + s.own);
    // The points of the rear shields.
    let k = ring(t).rem_euclid(1.0);
    let out = 0.010 * smooth(0.55, 0.85, t) * (k * k - 0.35) * smooth(0.90, 1.0, r);
    let dir = (o - vec2(MIDDLE, 0.0)).normalize_or(Vec2::X);
    let p = vec3(q.x + dir.x * out, y, (q.y + dir.y * out) * side);

    // Rays from where the shield grows.
    let own = 13.0 * s.own + 50.0 * (side - 1.0);
    let wave = 0.10 * noise(q * 30.0 + own);
    let rays = |n: f32, long: f32| noise(vec2((s.angle + wave) * n + own, s.far * long));
    let ray = 0.75 * rays(4.2, 7.0) + 0.60 * rays(11.0, 14.0) + 0.45 * rays(27.0, 26.0);
    let grain = noise(q * 210.0) + 0.6 * noise(q * 620.0);
    let out = smooth(0.012, 0.13, s.far);
    let dark = vec3(0.070, 0.026, 0.013);
    let brown = vec3(0.205, 0.078, 0.030);
    let amber = vec3(0.400, 0.205, 0.070);
    let light = ray + 0.10 * grain;
    let mut c = brown.lerp(dark, smooth(0.05, -0.75, light));
    c = c.lerp(
        amber,
        0.85 * smooth(0.05, 0.55, light) * (0.35 + 0.65 * out),
    );
    c = c.lerp(CREAM * 0.92, smooth(0.42, 0.78, light) * out);
    if s.own >= 20.0 {
        // The ring is plainer: brown with a light border.
        c = brown.lerp(dark, 0.6 * smooth(0.2, -0.6, light));
        c = c.lerp(amber, 0.6 * smooth(0.2, 0.7, light));
        c = c.lerp(CREAM * 0.85, smooth(0.984, 0.996, r));
    }
    // A film of green growth in the hollows.
    let film = smooth(0.1, 0.8, noise(q * 9.0 + 40.0) + 0.4 * noise(q * 45.0));
    c = c.lerp(vec3(0.115, 0.105, 0.045), 0.35 * film);
    let line = smooth(0.0031, 0.0012, s.seam + 0.0006 * noise(q * 160.0));
    (p, c.lerp(PALE * 0.92, 0.88 * line))
}

/// The underside: the ring from below, soft skin where neck and limbs come
/// out, and the belly plate.
#[must_use]
pub fn under(t: f32, r: f32, side: f32) -> (Vec3, Vec3) {
    let o = edge(t);
    let q = vec2(MIDDLE, 0.0).lerp(o, r);
    let k = ring(t).rem_euclid(1.0);
    let dir = (o - vec2(MIDDLE, 0.0)).normalize_or(Vec2::X);
    let out = 0.010 * smooth(0.55, 0.85, t) * (k * k - 0.35) * smooth(0.90, 1.0, r);
    let rim = along(RIM, o.x) - 0.012 * smooth(1.0, 0.975, r);
    // Open in front and behind, a bridge between.
    let open = smooth(0.47, 0.36, t).max(smooth(0.66, 0.76, t));
    let plate = along(PLATE, q.x) - 0.006 * smooth(0.0, 0.10, q.y);
    let down = smooth(0.86, 0.66 + 0.05 * open, r);
    let mut y = rim + (plate - rim) * down;
    let hole = open * smooth(0.93, 0.86, r) * smooth(0.70, 0.76, r);
    y += 0.018 * hole;
    let fold = noise(vec2(q.x * 26.0, q.y * 60.0)) + 0.6 * noise(q * 120.0);
    y += 0.0030 * hole * fold;
    // Shields of the belly.
    let mut seam = q.y;
    for x in [0.150f32, 0.265, 0.405, 0.560, 0.720] {
        let bend = x + 0.05 * q.y * (x - 0.42).signum();
        seam = seam.min((q.x - bend).abs());
    }
    let seam = if down > 0.9 && hole < 0.3 { seam } else { 1.0 };
    y += 0.0014 * smooth(0.004, 0.001, seam);
    let grain = noise(q * 24.0) + 0.5 * noise(q * 90.0);
    let mut c = vec3(0.660, 0.540, 0.300) * (1.0 + 0.08 * grain);
    c = c.lerp(vec3(0.42, 0.27, 0.13), 0.5 * smooth(0.004, 0.001, seam));
    c = c.lerp(vec3(0.560, 0.470, 0.300) * (1.0 + 0.16 * fold), hole);
    c = c.lerp(vec3(0.30, 0.16, 0.07), 0.55 * smooth(0.965, 0.995, r));
    (vec3(q.x + dir.x * out, y, (q.y + dir.y * out) * side), c)
}

// ---------------------------------------------------------------- the head

/// Where the snout is.
pub const SNOUT: f32 = -0.268;
/// Where head and neck go into the shell.
const NAPE: f32 = 0.400;
const CROWN: &[[f32; 2]] = &[
    [0.0, 0.030],
    [0.004, 0.041],
    [0.012, 0.052],
    [0.030, 0.067],
    [0.055, 0.079],
    [0.090, 0.088],
    [0.130, 0.090],
    [0.165, 0.083],
    [0.200, 0.064],
    [0.240, 0.040],
    [0.270, 0.027],
    [0.330, 0.036],
    [0.400, 0.050],
];
const CHIN: &[[f32; 2]] = &[
    [0.0, 0.012],
    [0.004, 0.006],
    [0.012, -0.004],
    [0.020, -0.012],
    [0.030, -0.019],
    [0.055, -0.029],
    [0.090, -0.036],
    [0.130, -0.041],
    [0.165, -0.046],
    [0.200, -0.054],
    [0.250, -0.072],
    [0.330, -0.092],
    [0.400, -0.096],
];
const CHEEK: &[[f32; 2]] = &[
    [0.0, 0.006],
    [0.004, 0.015],
    [0.012, 0.024],
    [0.030, 0.037],
    [0.055, 0.048],
    [0.090, 0.059],
    [0.130, 0.066],
    [0.165, 0.063],
    [0.200, 0.058],
    [0.235, 0.072],
    [0.270, 0.112],
    [0.330, 0.172],
    [0.400, 0.205],
];
/// The slit of its mouth.
const LIP: &[[f32; 2]] = &[
    [0.0, -0.002],
    [0.012, -0.003],
    [0.030, -0.001],
    [0.055, -0.001],
    [0.080, -0.003],
    [0.092, -0.005],
];
/// Its eye: along the head, and up.
pub const LOOK: Vec2 = vec2(0.060, 0.041);
pub const BALL: f32 = 0.0195;

/// Shields of the head: back from the snout, and round from the middle of
/// its crown.
const HEAD: [Vec2; 11] = [
    vec2(0.024, 0.010),
    vec2(0.053, 0.000),
    vec2(0.055, 0.020),
    vec2(0.083, 0.000),
    vec2(0.089, 0.026),
    vec2(0.115, 0.013),
    vec2(0.114, 0.036),
    vec2(0.142, 0.011),
    vec2(0.140, 0.031),
    vec2(0.162, 0.010),
    vec2(0.163, 0.028),
];

/// The shield of the head at `q`: how far its seam is, and its number.
fn plates(q: Vec2) -> (f32, f32) {
    let (mut near, mut next, mut own) = (9.0f32, 9.0f32, 0.0f32);
    let mut see = |s: Vec2, k: f32| {
        let d = s.distance(q);
        if d < near {
            (next, near, own) = (near, d, k);
        } else if d < next {
            next = d;
        }
    };
    for (i, s) in HEAD.iter().enumerate() {
        see(*s, i as f32);
        if s.y > 0.0 {
            see(vec2(s.x, -s.y), i as f32);
        }
    }
    // Rows of smaller ones on its temple and cheek.
    for i in 0..4 {
        for j in 0..5 {
            let (x, y) = (i as f32, j as f32);
            let shift = if i % 2 == 0 { 0.0 } else { 0.0105 };
            let (a, b) = (luck(x, y), luck(x + 9.0, y));
            let s = vec2(
                0.0925 + 0.0215 * x + 0.007 * (a - 0.5),
                0.057 + 0.0215 * y + shift + 0.007 * (b - 0.5),
            );
            see(s, 20.0 + x * 7.0 + y);
        }
    }
    (0.5 * (next - near), own)
}

/// Head and neck without anything cut into them, `x` back from the snout,
/// `a` from the throat 0 to the crown 1.
#[must_use]
pub fn skull(x: f32, a: f32) -> Vec3 {
    let (top, low, wide) = (along(CROWN, x), along(CHIN, x), along(CHEEK, x));
    let (s, c) = ((a - 0.5) * PI).sin_cos();
    let mid = 0.5 * (top + low);
    // Its tip is round and closed.
    let k = 1.0 - (x / 0.005).min(1.0);
    let tip = (1.0 - k * k).max(0.0).sqrt();
    let wide = wide * tip;
    vec3(
        x + SNOUT,
        mid + 0.5 * (top - low) * tip * s.signum() * s.abs().powf(0.92),
        wide * c.max(0.0).powf(0.80),
    )
}

/// Head and neck as they are.
#[must_use]
pub fn head(x: f32, a: f32, side: f32) -> (Vec3, Vec3) {
    let mut p = skull(x, a);
    let e = 0.002;
    let dx = skull((x + e).min(NAPE), a) - skull((x - e).max(0.0), a);
    let da = skull(x, (a + e).min(1.0)) - skull(x, (a - e).max(0.0));
    let n = dx.cross(da).normalize_or(Vec3::Y);
    // Round from the crown.
    let (tall, wide) = (along(CROWN, x) - along(CHIN, x), along(CHEEK, x));
    let round = (1.0 - a) * PI * 0.5 * (0.5 * tall + wide);
    let q = vec2(x, round);
    let q = q + 0.0016 * vec2(noise(q * 70.0), noise(q * 70.0 + 5.0));
    let (seam, own) = plates(q);
    let lip = along(LIP, x);
    let mouth = smooth(0.094, 0.086, x);
    let slit = (p.y - lip).abs();
    let beak = mouth
        * smooth(0.030, 0.020, p.y - lip - 0.10 * (0.03 - x).max(0.0))
        * smooth(-0.022, -0.016, p.y - lip)
        * smooth(0.088, 0.066, x);
    let scaled = smooth(0.176, 0.160, x) * (1.0 - beak) * smooth(lip - 0.030, lip - 0.018, p.y);
    // An almond that rises backwards, in the middle of a broad round lid.
    let look = Vec2::from_angle(-0.62).rotate(vec2(x - LOOK.x, p.y - LOOK.y));
    let (u, v) = (look.x / 0.0186, (look.y + 0.0022) / 0.0100);
    let ring = vec2(u, v * (1.0 + 0.35 * u * u)).length();
    let lids = vec2(look.x / 0.0330, look.y / 0.0265).length();
    let far = if ring > 1.0 {
        (ring - 1.0) / (ring - 1.0 + 1.6 * (1.0 - lids).max(0.0001))
    } else {
        0.0
    };

    let mut out = 0.0;
    out += scaled * (0.0016 * smooth(0.0, 0.006, seam) - 0.0008);
    // Folds of the neck run round it, with small scales between them.
    let neck = smooth(0.160, 0.215, x);
    let bend = 1.1 * noise(vec2(x * 11.0, a * 4.0)) + 0.25 * noise(vec2(x * 30.0, a * 11.0));
    let ridge = |f: f32| {
        let n = noise(vec2(x * f + bend, a * 2.4 + f));
        1.0 - 2.0 * (n * n + 0.012).sqrt()
    };
    let fold = 0.75 * ridge(40.0) + 0.25 * ridge(95.0);
    let pebble = noise(vec2(x * 300.0, round * 300.0));
    out += neck * (0.0024 * fold + 0.0003 * pebble);
    let throat = smooth(lip - 0.018, lip - 0.028, p.y) * (1.0 - neck);
    out += throat * (0.0007 * fold + 0.0004 * pebble);
    // The mouth is cut in, the upper beak hangs over a little.
    out -= mouth * 0.0036 * smooth(0.0014, 0.0003, slit);
    out += mouth * 0.0016 * smooth(0.0, 0.002, p.y - lip) * smooth(0.016, 0.004, p.y - lip);
    // Lids round the eye, the ball deep between them.
    out += 0.0052 * smooth(1.0, 0.10, far) * smooth(0.80, 1.06, ring);
    out -= 0.0200 * smooth(1.02, 0.80, ring);
    let crease = (far * 26.0 + 1.6 * noise(look * 60.0)).sin();
    out += 0.0004 * crease * smooth(1.0, 1.1, ring) * smooth(1.0, 0.8, far);
    let nose = p.distance(skull(0.0075, 0.84)) / 0.0032;
    out += 0.0010 * smooth(2.0, 1.2, nose) - 0.0065 * smooth(1.0, 0.45, nose);
    p += n * out;

    // Rust and black shields in cream.
    let l = luck(own, 3.0);
    let top = smooth(0.052, 0.034, round);
    let grain = noise(q * 260.0) + 0.5 * noise(q * 800.0);
    let black = vec3(0.028, 0.021, 0.018);
    let rust = vec3(0.265, 0.098, 0.038);
    let patch = 0.55 * noise(q * 55.0 + own) + 0.8 * l - 1.15 + 1.25 * top;
    let mut c = black.lerp(rust, smooth(0.0, 0.6, patch) * smooth(0.0010, 0.0050, seam));
    c = c.lerp(rust * 1.5, 0.35 * top * smooth(0.5, 1.0, patch));
    c *= 1.0 + 0.10 * grain;
    let border = 0.0014 + 0.0018 * (1.0 - top) * (0.6 + 0.8 * l);
    c = c.lerp(
        PALE,
        smooth(border + 0.0009, border - 0.0004, seam + 0.0004 * grain),
    );
    let skin = CREAM.lerp(vec3(0.46, 0.33, 0.15), smooth(0.35, 0.75, a) * 0.8);
    let skin = skin * (1.0 + 0.16 * fold + 0.08 * pebble);
    let spot = smooth(
        0.0,
        0.6,
        noise(vec2(x * 95.0, round * 150.0)) + 0.3 * pebble,
    ) * smooth(0.35, 0.75, a);
    let skin = skin.lerp(vec3(0.150, 0.062, 0.030), 0.80 * spot);
    c = skin.lerp(c, scaled);
    // The beak: horn, streaked up and down.
    let streak =
        0.8 * noise(vec2(x * 60.0, p.y * 28.0)) + 0.35 * noise(vec2(x * 420.0, p.y * 40.0));
    let horn = vec3(0.420, 0.290, 0.150).lerp(
        vec3(0.075, 0.046, 0.030),
        smooth(-0.25, 0.75, streak + 0.5 * smooth(0.012, 0.050, x) - 0.35),
    );
    let horn = horn.lerp(CREAM * 0.95, smooth(0.002, -0.004, p.y - lip) * 0.75);
    c = c.lerp(horn, beak);
    c = c.lerp(
        vec3(0.030, 0.018, 0.014),
        mouth * smooth(0.0010, 0.0003, slit),
    );
    let lid = CREAM.lerp(
        vec3(0.085, 0.058, 0.042),
        0.55 * smooth(-0.1, 0.9, crease * 0.45 + 0.30 * grain),
    );
    c = c.lerp(lid, smooth(1.0, 0.86, far));
    c = c.lerp(vec3(0.020, 0.014, 0.012), smooth(1.16, 0.98, ring));
    c = c.lerp(vec3(0.020, 0.014, 0.012), smooth(1.05, 0.7, nose));
    (p * vec3(1.0, 1.0, side), c)
}

/// The middles of its eyes, the left one first.
#[must_use]
pub fn eyes() -> [Vec3; 2] {
    let (top, low) = (along(CROWN, LOOK.x), along(CHIN, LOOK.x));
    let s = (2.0 * LOOK.y - top - low) / (top - low);
    let z = skull(LOOK.x, s.asin() / PI + 0.5).z;
    [1.0f32, -1.0].map(|side| {
        vec3(
            LOOK.x + SNOUT + 0.002,
            LOOK.y - 0.002,
            (z - 0.92 * BALL) * side,
        )
    })
}

/// Dark brown with a wide pupil, `d` out from the middle of the ball.
#[must_use]
pub fn iris(d: Vec3) -> Vec3 {
    let out = d.x.hypot(d.y);
    let spoke = noise(vec2(d.y.atan2(d.x) * 14.0, out * 9.0));
    let brown = vec3(0.050, 0.026, 0.013) * (1.0 + 0.5 * spoke);
    let c = Vec3::splat(0.003).lerp(brown, smooth(0.36, 0.42, out));
    c.lerp(vec3(0.012, 0.009, 0.008), smooth(0.66, 0.78, out))
}

// ------------------------------------------------------------- the flippers

/// A flipper of the left (1) or right (-1) side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Limb {
    Fore(f32),
    Hind(f32),
}

pub const LIMBS: [Limb; 4] = [
    Limb::Fore(1.0),
    Limb::Fore(-1.0),
    Limb::Hind(1.0),
    Limb::Hind(-1.0),
];

struct Paddle {
    root: Vec3,
    /// Its middle, out and back from the root.
    line: &'static [Vec2],
    wide: &'static [[f32; 2]],
    thick: &'static [[f32; 2]],
    /// How steeply it hangs.
    down: f32,
    /// Rows of scales from the front edge to the rear one, and how many lie
    /// in each.
    rows: &'static [f32],
    count: &'static [f32],
}

static FORE: Paddle = Paddle {
    root: vec3(0.150, -0.040, 0.215),
    line: &[
        vec2(0.0, 0.0),
        vec2(0.10, -0.030),
        vec2(0.20, -0.032),
        vec2(0.30, 0.008),
        vec2(0.395, 0.080),
        vec2(0.470, 0.170),
        vec2(0.520, 0.268),
    ],
    wide: &[
        [0.0, 0.125],
        [0.18, 0.122],
        [0.34, 0.140],
        [0.50, 0.132],
        [0.68, 0.108],
        [0.84, 0.076],
        [0.94, 0.050],
        [1.0, 0.036],
    ],
    thick: &[
        [0.0, 0.040],
        [0.20, 0.032],
        [0.40, 0.020],
        [0.70, 0.011],
        [1.0, 0.0050],
    ],
    down: 0.30,
    rows: &[0.0, 0.25, 0.39, 0.51, 0.62, 0.74, 1.0],
    count: &[17.0, 23.0, 29.0, 31.0, 27.0, 20.0],
};

static HIND: Paddle = Paddle {
    root: vec3(0.800, -0.045, 0.130),
    line: &[
        vec2(0.0, 0.0),
        vec2(0.045, 0.050),
        vec2(0.090, 0.105),
        vec2(0.130, 0.165),
        vec2(0.160, 0.230),
    ],
    wide: &[
        [0.0, 0.085],
        [0.25, 0.088],
        [0.50, 0.112],
        [0.75, 0.134],
        [1.0, 0.116],
    ],
    thick: &[[0.0, 0.032], [0.30, 0.021], [0.65, 0.011], [1.0, 0.0050]],
    down: 0.22,
    rows: &[0.0, 0.20, 0.37, 0.53, 0.69, 0.84, 1.0],
    count: &[10.0, 12.0, 14.0, 14.0, 13.0, 11.0],
};

impl Limb {
    fn paddle(self) -> &'static Paddle {
        match self {
            Self::Fore(_) => &FORE,
            Self::Hind(_) => &HIND,
        }
    }

    #[must_use]
    pub fn side(self) -> f32 {
        match self {
            Self::Fore(s) | Self::Hind(s) => s,
        }
    }

    /// Where it turns.
    #[must_use]
    pub fn root(self) -> Vec3 {
        self.paddle().root * vec3(1.0, 1.0, self.side())
    }

    /// The way its upper face looks.
    #[must_use]
    pub fn up(self) -> Vec3 {
        let (s, c) = self.paddle().down.sin_cos();
        vec3(0.0, c, s * self.side())
    }

    /// Out and back from the root: `u` from the front edge 0 to the rear 1,
    /// `v` from the root 0 to the tip 1.
    fn flat(self, u: f32, v: f32) -> Vec2 {
        let f = self.paddle();
        let e = 0.01;
        let mid = curve(f.line, v);
        let run = (curve(f.line, v + e) - curve(f.line, v - e)).normalize_or(Vec2::X);
        let across = vec2(-run.y, run.x);
        let end = match self {
            Self::Fore(_) => (1.0 - smooth(0.90, 1.0, v).powi(2)).max(0.0).sqrt(),
            Self::Hind(_) => (1.0 - ((v - 0.70) / 0.30).max(0.0).powf(2.4))
                .max(0.0)
                .sqrt(),
        };
        let mut wide = along(f.wide, v) * end;
        // The rear edge is let out between the scales.
        let teeth = (v * f.count[5] * TAU).cos();
        wide += smooth(0.8, 1.0, u) * 0.0030 * teeth * smooth(0.2, 0.4, v) * end;
        mid + across * (u - 0.46) * wide
    }

    /// The nearest seam between its scales, in lengths of the shell, and a
    /// number of the scale.
    fn scale(self, u: f32, v: f32) -> (f32, f32, Vec2) {
        let f = self.paddle();
        let at = f.rows.iter().rposition(|&r| u >= r).unwrap_or(0).min(5);
        let (mut near, mut next, mut own, mut from) = (9.0f32, 9.0f32, 0.0, Vec2::ZERO);
        for row in at.saturating_sub(1)..=(at + 1).min(5) {
            let n = f.count[row];
            let shift = if row % 2 == 0 { 0.5 } else { 0.0 };
            let k = (v * n - shift).floor();
            for j in -1..=1 {
                let k = k + j as f32;
                let (a, b) = (luck(k, row as f32), luck(k + 40.0, row as f32));
                let sv = (k + shift + 0.5 + 0.34 * (a - 0.5)) / n;
                let mid = 0.5 * (f.rows[row] + f.rows[row + 1]);
                let mid = if row == 0 { 0.10 } else { mid };
                let mid = if row == 5 { 0.90 } else { mid };
                let su = mid + 0.05 * (b - 0.5);
                // Laid flat there, so that they fit round the bend.
                let d = vec2(
                    (su - u) * along(f.wide, v),
                    (sv - v) * f.line.len() as f32 * 0.09,
                );
                let l = d.length();
                if l < near {
                    (next, near, own, from) = (near, l, k * 7.0 + row as f32, d);
                } else if l < next {
                    next = l;
                }
            }
        }
        (0.5 * (next - near), own, from)
    }

    /// Its place and colour; `face` is 1 above and -1 below.
    #[must_use]
    pub fn at(self, face: f32, u: f32, v: f32) -> (Vec3, Vec3) {
        let f = self.paddle();
        let side = self.side();
        let q = self.flat(u, v);
        let (s, c) = f.down.sin_cos();
        let shape = match self {
            // Thick in front, like a wing.
            Self::Fore(_) => (u * (1.0 - u)).max(0.0).sqrt() * (2.35 - 1.10 * u),
            Self::Hind(_) => (u * (1.0 - u)).max(0.0).sqrt() * 1.9,
        };
        let (seam, own, from) = self.scale(u, v);
        let skin = smooth(0.26, 0.12, v + 0.05 * noise(vec2(u * 6.0, own)));
        let mut thick = along(f.thick, v) * shape;
        let relief = 0.0016 * smooth(0.0, 0.005, seam) * (1.0 - 0.6 * skin);
        let fold = noise(vec2(v * 34.0 + 1.6 * noise(q * 14.0), u * 5.0)) + 0.5 * noise(q * 130.0);
        thick += (relief + 0.0034 * skin * fold) * smooth(0.0, 0.10, u) * smooth(1.0, 0.90, u);
        let mut p = f.root + vec3(q.y, -s * q.x, c * q.x);
        // The arm droops a little to the tip.
        p.y -= 0.22 * (q.x - 0.24).max(0.0).powi(2);
        p.z *= side;
        p += self.up() * face * thick;

        let l = luck(own, 11.0);
        let grain = noise(q * 230.0) + 0.5 * noise(q * 700.0);
        let black = vec3(0.026, 0.020, 0.018);
        let rust = vec3(0.250, 0.115, 0.050);
        // The big scales in front are brown towards the edge.
        let warm = smooth(0.30, 0.02, u) + 0.5 * smooth(0.80, 1.0, u);
        let patch = 0.75 * warm + 0.6 * l - 0.45 + 26.0 * from.x + 0.35 * noise(q * 60.0);
        let mut c = black.lerp(rust, smooth(0.0, 0.7, patch) * smooth(0.0005, 0.0045, seam));
        c *= 1.0 + 0.10 * grain;
        let border = 0.0016 + 0.0007 * l;
        let mut line = smooth(border + 0.0008, border - 0.0004, seam + 0.0003 * grain);
        if face < 0.0 {
            // Below it is cream, dusky towards the tip.
            let dusk = smooth(0.45, 0.95, v + 0.25 * (l - 0.5)) * smooth(0.001, 0.005, seam);
            c = CREAM.lerp(vec3(0.16, 0.105, 0.065), 0.75 * dusk);
            line *= 0.8;
        }
        c = c.lerp(PALE, line);
        let bare = CREAM.lerp(
            vec3(0.44, 0.32, 0.15),
            0.55 * smooth(-0.3, 0.6, noise(q * 11.0)),
        );
        let bare = bare * (1.0 + 0.17 * fold);
        c = c.lerp(bare, skin);
        // One claw on the front edge.
        if matches!(self, Self::Fore(_)) {
            let claw = vec2(u / 0.07, (v - 0.585) / 0.016).length();
            p.x -= 0.013 * smooth(1.0, 0.1, claw);
            c = c.lerp(vec3(0.30, 0.20, 0.11), smooth(1.0, 0.7, claw));
        }
        (p, c)
    }

    /// The same place when it is turned at the shoulder, more so towards the
    /// tip: lifted, swept back, and twisted with its front edge down.
    #[must_use]
    pub fn turned(self, p: Vec3, v: f32, by: Vec3) -> Vec3 {
        let s = self.side();
        let root = self.root();
        let much = 0.72 + 0.50 * v;
        let turn = Quat::from_rotation_y(-s * by.y)
            * Quat::from_rotation_x(-s * by.x * much)
            * Quat::from_axis_angle(vec3(0.2, -0.3, s).normalize(), by.z * v);
        root + turn * (p - root)
    }
}

/// The short tail, `u` round it and `v` to its tip.
#[must_use]
pub fn tail(u: f32, v: f32) -> (Vec3, Vec3) {
    let (s, c) = (u * TAU).sin_cos();
    let r = 0.024 * (1.0 - v.powf(2.2)).max(0.0).sqrt();
    let fold = noise(vec2(v * 22.0, u * 6.0));
    let r = r * (1.0 + 0.05 * fold);
    (
        vec3(0.905 + 0.135 * v, -0.036 - 0.020 * v + r * s, r * 1.15 * c),
        vec3(0.40, 0.31, 0.18) * (1.0 + 0.2 * fold),
    )
}

// ----------------------------------------------------------------- the game

/// Trunk, head, the left fore flipper in three, the right one, and the rear
/// ones.
const BONES: usize = 10;

/// From the plan into the space of a game: ahead is +z, left +x.
fn set(p: Vec3) -> Vec3 {
    vec3(p.z, p.y, MIDDLE - p.x) * LONG
}

fn bones() -> [Vec3; BONES] {
    let mut all = [Vec3::ZERO; BONES];
    all[1] = set(vec3(0.020, 0.0, 0.0));
    for (i, s) in [1.0f32, -1.0].into_iter().enumerate() {
        let limb = Limb::Fore(s);
        all[2 + 3 * i] = set(limb.root());
        for (j, v) in [(1, 0.36f32), (2, 0.68)] {
            all[2 + 3 * i + j] = set((limb.at(1.0, 0.5, v).0 + limb.at(-1.0, 0.5, v).0) * 0.5);
        }
        all[8 + i] = set(Limb::Hind(s).root());
    }
    all
}

fn two(a: usize, b: usize, t: f32) -> Held {
    ([a as u8, b as u8, 0, 0], [1.0 - t, t, 0.0, 0.0])
}

/// One of its eyes with what is round it.
fn orbit(at: Vec3, side: f32) -> Orbit {
    let gaze = vec3(-0.25, 0.10, side).normalize() * BALL;
    let far = |d: Vec3| set(at + d) - set(at);
        Orbit {
        who: AnimalEye::Turtle,
        bone: 1,
        at: set(at),
        gaze: far(gaze),
        nose: far(Vec3::NEG_X),
        clear: 0.70,
        open: vec2(0.94, 0.74),
        oval: false,
        reach: 0.90,
        dark: 0.30,
        edge: Vec3::splat(0.012),
    }
}

/// The same as [`grow`] with eyes that look about and shut.
#[must_use]
pub fn grow_seeing() -> (Body, Lids) {
    let mut body = grow();
    let lids = orbit(eyes()[0], 1.0).moves(&mut body, 0.0, true);
    (body, lids)
}

/// The body for a game, in metres.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay::default();
    let sized = |nu: usize, nv: usize, f: &dyn Fn(f32, f32) -> (Vec3, Vec3)| -> Vec<(Vec3, Vec3)> {
        (0..(nu + 1) * (nv + 1))
            .map(|k| {
                let (i, j) = (k % (nu + 1), k / (nu + 1));
                let (p, colour) = f(i as f32 / nu as f32, j as f32 / nv as f32);
                (set(p), colour)
            })
            .collect()
    };
    for side in [1.0f32, -1.0] {
        let (nu, nv) = (260usize, 120usize);
        let grid = sized(nu, nv, &|u, v| back(u, v, side));
        c.sheet(nu, nv, &grid, |_| Vec3::Y, [0.30, 0.0], |_| two(0, 0, 0.0));
        let (nu, nv) = (110usize, 60usize);
        let grid = sized(nu, nv, &|u, v| under(u, v, side));
        c.sheet(
            nu,
            nv,
            &grid,
            |_| Vec3::NEG_Y,
            [0.32, 0.0],
            |_| two(0, 0, 0.0),
        );
        let (nu, nv) = (120usize, 220usize);
        let grid = sized(nu, nv, &|a, v| head(NAPE * v.powf(1.4), a, side));
        let out = |k: usize| {
            let f = ((k % (nu + 1)) as f32 / nu as f32 - 0.5) * PI;
            let v = (k / (nu + 1)) as f32 / nv as f32;
            vec3(side * (f.cos() + 0.001), f.sin(), smooth(0.04, 0.0, v)).normalize()
        };
        c.sheet(nu, nv, &grid, out, [0.38, 0.0], |k| {
            let x = NAPE * ((k / (nu + 1)) as f32 / nv as f32).powf(1.4);
            two(0, 1, smooth(0.330, 0.200, x))
        });
    }
    for limb in LIMBS {
        let (nu, nv, first) = match limb {
            Limb::Fore(s) => (64usize, 170usize, if s > 0.0 { 2 } else { 5 }),
            Limb::Hind(s) => (56, 80, if s > 0.0 { 8 } else { 9 }),
        };
        for face in [1.0f32, -1.0] {
            let grid = sized(nu, nv, &|u, v| limb.at(face, u, v));
            let out = limb.up() * face;
            let out = vec3(out.z, out.y, -out.x);
            c.sheet(
                nu,
                nv,
                &grid,
                |_| out,
                [0.40, 0.0],
                |k| {
                    let v = (k / (nu + 1)) as f32 / nv as f32;
                    if first >= 8 {
                        two(0, first, smooth(0.0, 0.25, v))
                    } else if v < 0.24 {
                        two(0, first, smooth(0.0, 0.16, v))
                    } else if v < 0.52 {
                        two(first, first + 1, smooth(0.26, 0.48, v))
                    } else {
                        two(first + 1, first + 2, smooth(0.56, 0.80, v))
                    }
                },
            );
        }
    }
    let grid = sized(24, 16, &tail);
    let out = |k: usize| {
        let (s, c) = ((k % 25) as f32 / 24.0 * TAU).sin_cos();
        vec3(c, s, -0.2).normalize()
    };
    c.sheet(24, 16, &grid, out, [0.45, 0.0], |_| two(0, 0, 0.0));
    for (at, side) in eyes().into_iter().zip([1.0f32, -1.0]) {
        orbit(at, side).fit(&mut c);
    }
    c.done(&bones())
}

/// One that rows through the water with both fore flippers, like slow wings,
/// and steers with the rear ones.
#[derive(Clone, Debug)]
pub struct Rower {
    pub way: Swimmer,
    /// Where in a beat its flippers are.
    beat: f32,
    work: f32,
    ride: Ride,
}

/// How it rows, and the length of its shell in metres.
const OAR: Oar = fins::GREEN_TURTLE;
const SHELL: f32 = 0.001 * LONG;

impl Rower {
    #[must_use]
    pub fn new(at: Vec3, yaw: f32, time: f32) -> Self {
        let stroke = Stroke {
            fast: 2.6,
            slow: 0.55,
            rate: 1.0,
            sweep: 0.0,
            lag: 0.0,
            row: 0.0,
            turn: 0.75,
            rises: false,
        };
        let rest = bones().into_iter().map(|p| p * 0.001).collect();
        Self {
            way: Swimmer::new(stroke, rest, at, yaw, time),
            beat: time.fract(),
            work: 0.6,
            ride: Ride::default(),
        }
    }

    pub fn step(&mut self, dt: f32, place: Vec3, hurry: bool) {
        self.way.step(dt, place, hurry);
        let quick = self.way.speed / SHELL;
        let rate = OAR.rate(quick);
        self.beat = (self.beat + dt * rate).fract();
        let work = 0.20 + 0.80 * smooth(0.05, 0.42, quick);
        self.work += (work - self.work) * (1.0 - (-1.2 * dt).exp());
        let push = OAR.push(self.beat);
        let high = OAR.at(self.beat).x * self.work;
        self.ride.step(dt, push, OAR.usual(quick), high, rate);
        let on = self.ride.surge() * OAR.ride[0] * self.work * self.way.speed * dt;
        self.way.at += self.way.ahead() * on;
    }

    /// Lift, sweep back and twist of a fore flipper.
    #[must_use]
    pub fn oar(beat: f32) -> Vec3 {
        OAR.at(beat)
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let Swimmer {
            at,
            yaw,
            tilt,
            lies: bend,
            time,
            ref rest,
            ..
        } = self.way;
        let trunk = Quat::from_rotation_y(yaw)
            * Quat::from_rotation_x(-tilt - 0.09 * self.ride.nod())
            * Quat::from_rotation_z((-0.55 * bend).clamp(-0.5, 0.5) + 0.03 * (time * 0.6).sin());
        // Each pull lifts it a little.
        let at = at + Vec3::Y * OAR.ride[1] * SHELL * self.ride.up();
        let mut joints = vec![(trunk, at)];
        let hang = |joints: &[(Quat, Vec3)], from: usize, bone: usize, turn: Quat| {
            let (up, start): (Quat, Vec3) = joints[from];
            (
                (up * turn).normalize(),
                start + up * (rest[bone] - rest[from]),
            )
        };
        // The head stays level while the shell nods.
        let look = Quat::from_rotation_y(0.30 * bend + 0.10 * (time * 0.37).sin())
            * Quat::from_rotation_x(
                -0.25 * tilt + 0.07 * self.ride.nod() + 0.05 * (time * 0.51).sin(),
            );
        joints.push(hang(&joints, 0, 1, look));
        for (i, s) in [1.0f32, -1.0].into_iter().enumerate() {
            // At rest they are held out and a little back.
            let still = vec3(-0.10 + 0.05 * (time * 0.8).sin(), 0.35, 0.0);
            // In a turn the outer one reaches further, the inner one brakes.
            let work = self.work * (1.0 - 0.30 * (bend * s).clamp(0.0, 1.0));
            let key = |late: f32| still.lerp(Self::oar(self.beat - late), work);
            let own = key(0.0) + vec3(0.0, 0.25 * bend * s, 0.0);
            let k = 2 + 3 * i;
            // Each part turns about its own length, a third of the twist in
            // each, so that the tip has all of it.
            let along = |a: usize, b: usize| (rest[b] - rest[a]).normalize() * s;
            let turn = Quat::from_rotation_y(s * own.y)
                * Quat::from_rotation_z(s * own.x)
                * Quat::from_axis_angle(along(k, k + 1), own.z / 3.0);
            joints.push(hang(&joints, 0, k, turn));
            for j in 1..3 {
                // The blade follows the arm.
                let late = key(0.035 * j as f32);
                let turn = Quat::from_rotation_z(s * 0.60 * (late.x - own.x))
                    * Quat::from_axis_angle(along(k + j - 1, k + j), late.z / 3.0);
                joints.push(hang(&joints, k + j - 1, k + j, turn));
            }
        }
        for (i, s) in [1.0f32, -1.0].into_iter().enumerate() {
            // Tucked in behind the shell while it rows straight on; spread
            // and turned as a rudder.
            let tuck = 0.42 * self.work * (1.0 - 0.7 * bend.abs().min(1.0));
            let turn = Quat::from_rotation_y(-0.45 * bend + s * (tuck + 0.05 * (time * 0.7).sin()))
                * Quat::from_rotation_x(-0.10 * self.ride.nod() + 0.25 * tilt)
                * Quat::from_rotation_z(s * 0.08 * (time * 0.9 + i as f32).sin());
            joints.push(hang(&joints, 0, 8 + i, turn));
        }
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn its_body_is_whole() {
        let pose = Rower::new(Vec3::ZERO, 0.0, 0.0).pose();
        crate::swim::look_over(&grow(), &pose, 1.27);
    }

    #[test]
    fn it_swims_to_its_places() {
        let mut one = Rower::new(vec3(1.0, 0.0, 1.0), 2.0, 0.3);
        for place in [vec3(7.0, 1.0, 0.0), vec3(-4.0, -1.0, -6.0)] {
            let mut near = f32::MAX;
            for i in 0..60 * 60 {
                let was = one.pose().joints;
                one.step(1.0 / 60.0, place, i < 600);
                for (a, b) in was.iter().zip(one.pose().joints) {
                    assert!(b.1.is_finite() && a.1.distance(b.1) < 0.12, "it jumped");
                }
                near = near.min(one.way.at.distance(place));
            }
            assert!(near < 0.8, "{near} m from its place");
        }
    }

    #[test]
    fn its_shell_has_the_right_shields() {
        let mut own: Vec<u32> = Vec::new();
        for i in 0..200 {
            for j in 0..100 {
                let s = shield(i as f32 / 199.0, j as f32 / 99.0);
                if s.seam > 0.006 {
                    own.push(s.own as u32);
                }
            }
        }
        own.sort_unstable();
        own.dedup();
        let count = |a: u32, b: u32| own.iter().filter(|&&k| k >= a && k < b).count();
        assert_eq!(count(0, 10), 5, "five in the middle");
        assert_eq!(count(10, 20), 4, "four at each side");
        assert_eq!(count(20, 40), 13, "one in front and twelve round the edge");
    }

    #[test]
    fn nothing_jerks() {
        let mut one = Rower::new(Vec3::ZERO, 0.0, 0.3);
        crate::swim::no_jerks("turtle", SHELL, 0.20, |dt, place, hurry| {
            one.step(dt, place, hurry);
            (one.way.at, one.pose())
        });
    }
}
