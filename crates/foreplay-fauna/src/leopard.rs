//! A leopard shark for the game and for its portrait. Outline, fins and the
//! order of its saddles and spots are measured on a photograph of a stranded
//! one (iNaturalist, CC0). In the plan one unit is its length from snout to
//! tail tip.

use crate::coat::smooth;
use crate::flesh::Body;
use crate::garibaldi::{along, noise};
use crate::lids::Orbit;
use crate::swim::{Stroke, Swimmer, spine_held, water};
use crate::wing::{Clay, Held, settle};
use bevy_math::{FloatExt, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::cell::Cell;
use std::f32::consts::PI;

type Line = [[f32; 2]];

const BACK: &Line = &[
    [0.0, 0.0002],
    [0.0008, 0.0052],
    [0.0035, 0.0104],
    [0.010, 0.0162],
    [0.035, 0.0278],
    [0.075, 0.0400],
    [0.13, 0.049],
    [0.20, 0.054],
    [0.29, 0.058],
    [0.40, 0.055],
    [0.50, 0.048],
    [0.60, 0.040],
    [0.71, 0.030],
    [0.78, 0.025],
    [0.86, 0.030],
    [0.93, 0.039],
    [0.985, 0.049],
    [1.0, 0.050],
];
const BELLY: &Line = &[
    [0.0, -0.0002],
    [0.0008, -0.0038],
    [0.0040, -0.0074],
    [0.014, -0.0120],
    [0.040, -0.0205],
    [0.08, -0.0310],
    [0.13, -0.041],
    [0.20, -0.047],
    [0.32, -0.050],
    [0.45, -0.047],
    [0.55, -0.038],
    [0.65, -0.028],
    [0.74, -0.018],
    [0.80, -0.008],
    [0.86, 0.006],
    [0.93, 0.024],
    [0.985, 0.042],
    [1.0, 0.049],
];
const WIDE: &Line = &[
    [0.0, 0.0002],
    [0.0008, 0.0085],
    [0.0030, 0.0158],
    [0.008, 0.0242],
    [0.025, 0.0385],
    [0.055, 0.0490],
    [0.09, 0.053],
    [0.14, 0.055],
    [0.22, 0.054],
    [0.32, 0.052],
    [0.42, 0.046],
    [0.52, 0.036],
    [0.62, 0.026],
    [0.72, 0.017],
    [0.80, 0.011],
    [0.88, 0.006],
    [0.95, 0.003],
    [1.0, 0.0006],
];

/// Saddles over the back: middle, half the width, how far down they reach.
const SADDLES: [[f32; 3]; 19] = [
    [0.070, 0.0036, 0.30],
    [0.099, 0.0034, 0.34],
    [0.082, 0.0060, 0.42],
    [0.116, 0.0135, 0.62],
    [0.147, 0.0050, 0.34],
    [0.176, 0.0110, 0.58],
    [0.212, 0.0070, 0.46],
    [0.250, 0.0150, 0.62],
    [0.292, 0.0070, 0.42],
    [0.338, 0.0210, 0.64],
    [0.402, 0.0190, 0.64],
    [0.442, 0.0060, 0.30],
    [0.482, 0.0165, 0.66],
    [0.522, 0.0060, 0.26],
    [0.560, 0.0155, 0.70],
    [0.632, 0.0150, 0.72],
    [0.694, 0.0140, 0.72],
    [0.752, 0.0115, 0.78],
    [0.812, 0.0105, 0.80],
];
/// Spots on the flank and the tail: place, how far down, size.
const SPOTS: [[f32; 3]; 24] = [
    [0.090, 0.10, 0.0026],
    [0.133, 0.47, 0.0036],
    [0.131, 0.18, 0.0028],
    [0.145, 0.60, 0.0050],
    [0.196, 0.66, 0.0050],
    [0.232, 0.72, 0.0070],
    [0.271, 0.66, 0.0065],
    [0.300, 0.74, 0.0065],
    [0.319, 0.80, 0.0050],
    [0.370, 0.74, 0.0085],
    [0.434, 0.74, 0.0085],
    [0.460, 0.62, 0.0040],
    [0.520, 0.76, 0.0085],
    [0.596, 0.72, 0.0078],
    [0.606, 0.24, 0.0065],
    [0.663, 0.74, 0.0070],
    [0.723, 0.74, 0.0065],
    [0.724, 0.22, 0.0045],
    [0.782, 0.70, 0.0060],
    [0.842, 0.55, 0.0060],
    [0.870, 0.45, 0.0080],
    [0.905, 0.55, 0.0050],
    [0.930, 0.45, 0.0075],
    [0.968, 0.50, 0.0060],
];

pub const LOOK: Vec2 = vec2(0.060, 0.0075);
pub const BALL: f32 = 0.0088;
/// Half the length of its opening, and how far that goes up and down.
const OPEN: Vec3 = vec3(0.0074, 0.0030, 0.0046);

fn mix(p: f32) -> f32 {
    noise(vec2(p * 311.0, 4.0))
}

/// Darkness of the pattern: saddles with pale hearts, and spots.
fn pattern(x: f32, d: f32, side: f32) -> f32 {
    let deep = along(BACK, x) - along(BELLY, x);
    let q = vec2(x * 62.0, d * deep * 62.0);
    // Its two sides differ, but meet along the back.
    let apart = side * smooth(0.02, 0.30, d);
    let q = q + vec2(0.0, 3.0 * apart);
    let head = smooth(0.150, 0.100, x);
    let warp = 0.0030 * noise(q) + (0.0012 + 0.0002 * head) * noise(q * 2.7 + 8.0);
    let mut dark: f32 = 0.0;
    for [at, half, low] in SADDLES {
        let own = mix(at).lerp(mix(at + 0.01 * side), apart.abs());
        let at = at + 0.004 * apart * own;
        let low = low * (1.0 + 0.10 * own);
        // Narrow at the waist, a blot at its lower end, and round there.
        let half = half * (0.84 + 0.26 * smooth(0.45, 0.80, d / low) - 0.10 * smooth(0.0, 0.3, d));
        // On the head they are bent, each its own way.
        let sway = (d / low * 3.4 + 5.0 * mix(at + 0.3)).sin();
        let lean = 0.0035 * own * (d / low) + 0.0066 * head * sway;
        let r = 0.85 * half;
        let e = vec2((x - at - lean).abs() - half + r, (d - low) * deep + r);
        let e = e.max(Vec2::ZERO).length() + e.max_element().min(0.0) - r + warp;
        let on = smooth(0.0016, -0.0018, e);
        let heart = smooth(-0.30 * half, -0.90 * half, e) * smooth(0.005, 0.011, half);
        dark = dark.max(on * (1.0 - 0.46 * heart));
    }
    for [at, down, r] in SPOTS {
        let at = at + 0.006 * side * mix(at * 1.7);
        let e = vec2(x - at + warp, (d - down) * deep * 1.15 + 0.6 * warp).length() - r;
        let heart = smooth(-0.3 * r, -0.9 * r, e) * smooth(0.005, 0.008, r);
        dark = dark.max(0.95 * smooth(0.0016, -0.0018, e) * (1.0 - 0.38 * heart));
    }
    dark
}

/// Colour of the hide, `d` from the back 0 to the belly 1.
fn hide(x: f32, d: f32, side: f32) -> Vec3 {
    let p = vec2(x * 60.0, d * 5.0 + 9.0 * side);
    let grey = vec3(0.165, 0.158, 0.146) * (1.0 + 0.16 * noise(p) + 0.10 * noise(p * 4.0));
    let silver = vec3(0.350, 0.338, 0.312);
    let white = vec3(0.70, 0.69, 0.66);
    let pale = d + 0.05 * noise(p * 1.4 + 4.0) - 0.07 * smooth(0.11, 0.05, x);
    // The top of the snout is as dark as the back.
    let c = grey
        .lerp(silver, smooth(0.30, 0.66, pale) * smooth(0.02, 0.10, x))
        .lerp(white, smooth(0.68, 0.84, pale));
    let ink = vec3(0.052, 0.045, 0.039);
    c.lerp(
        ink,
        0.93 * pattern(x, d, side) * smooth(0.046, 0.066, x) * smooth(0.92, 0.80, d),
    )
}

/// The first gill slit, and from one to the next.
const GILL: f32 = 0.142;
const GAP: f32 = 0.0092;
/// Where the mouth is at the middle line.
const LIP: f32 = 0.046;

/// How far a gill slit is bent forward at the height `y`.
fn cleft(y: f32) -> f32 {
    -5.0 * (y + 0.012).powi(2)
}

/// How far the mouth runs back at a share of the width of the head.
fn bow(out: f32) -> f32 {
    0.036 * out.min(0.76).powf(1.8)
}

/// The rows of corners from snout to tail: closer at the head, and closest
/// along the mouth and each gill slit.
fn rows() -> Vec<f32> {
    const FINE: usize = 6000;
    let count = |x: f32| {
        let gills: f32 = (0..5)
            .map(|k| 9.0 * smooth(-0.0014, 0.0026, x - GILL - GAP * k as f32))
            .sum();
        400.0 * x.powf(1.0 / 1.35) + gills + 14.0 * smooth(-0.0034, 0.0044, x - LIP)
    };
    let mut all = vec![0.0];
    for i in 1..=FINE {
        let x = i as f32 / FINE as f32;
        if count(x) >= all.len() as f32 {
            all.push(x);
        }
    }
    *all.last_mut().expect("it has rows") = 1.0;
    all
}

/// Bends a row so that it runs along the mouth and the gill slits.
fn bent(x: f32, a: f32) -> f32 {
    let last = GILL + 4.0 * GAP;
    let gills = smooth(GILL - 0.035, GILL, x) * smooth(last + 0.035, last, x);
    let mouth = smooth(0.0, LIP, x) * smooth(LIP + 0.058, LIP, x) * smooth(0.64, 0.50, a);
    let mut put = x;
    if gills > 0.0 {
        for _ in 0..3 {
            let y = flank(put, a, 1.0).0.y;
            put = x + gills * cleft(y.clamp(-0.045, 0.030));
        }
    } else if mouth > 0.0 {
        let round = ((a - 0.5) * PI).cos().max(0.0).powf(0.58);
        put = x + mouth * bow(if a < 0.5 { round } else { 1.0 });
    }
    put
}

/// The hide with its lifts, `a` from belly 0 to back 1.
#[must_use]
pub fn flank(x: f32, a: f32, side: f32) -> (Vec3, Vec3) {
    let (top, low, wide) = (along(BACK, x), along(BELLY, x), along(WIDE, x).max(0.0004));
    let f = (a - 0.5) * PI;
    let y = (top + low) * 0.5 + (top - low) * 0.5 * f.sin();
    let head = smooth(0.13, 0.05, x);
    // A flat underside to the head, a ridge along the back.
    let round = f
        .cos()
        .max(0.0)
        .powf(0.80 - 0.22 * head * f32::from(u8::from(f < 0.0)));
    let z = wide * round;
    let d = (top - y) / (top - low).max(1e-4);
    let mut colour = hide(x, d, side);
    let mut lift = 0.0;
    // Five gill slits, the last two over the root of the breast fin.
    for i in 0..5 {
        let k = i as f32;
        let e = x - GILL - GAP * k - cleft(y) - 0.0004 * noise(vec2(y * 160.0, 3.0 * k));
        let there = smooth(0.004 - 0.001 * k, -0.002, y) * smooth(-0.031 + 0.0012 * k, -0.025, y);
        lift += there
            * (0.0011 * smooth(-0.008, -0.0006, e) * smooth(0.0002, -0.0004, e)
                - 0.0016 * (-((e - 0.0007) / 0.0007).powi(2)).exp());
        colour = colour.lerp(
            vec3(0.050, 0.030, 0.026),
            0.45 * there * (-((e - 0.0007) / 0.0006).powi(2)).exp(),
        );
    }
    let q = vec2(x, y);
    // The eye: a long opening, flat above and round below, under a shelf of a
    // brow with a crease over it. Below lies the pocket of its lower lid, and
    // a shallow furrow runs back to the slit of the spiracle.
    let e = q - LOOK;
    let high = if e.y > 0.0 { OPEN.y } else { OPEN.z };
    let r = vec2(e.x / OPEN.x, e.y / high).length();
    let (above, below) = (smooth(-0.001, 0.003, e.y), smooth(0.001, -0.003, e.y));
    lift += 0.0012 * above * smooth(0.98, 1.10, r) * smooth(2.7, 1.3, r);
    let crease = e.y - 0.0092 + 26.0 * e.x * e.x;
    lift -= 0.0005 * (-(crease / 0.0007).powi(2)).exp() * smooth(0.0085, 0.0045, e.x.abs());
    let pocket = (-((r - 1.62) / 0.30).powi(2)).exp() * below;
    lift += 0.0004 * below * (-((r - 1.14) / 0.12).powi(2)).exp() - 0.0011 * pocket;
    let back = e.y + 0.0012 + 0.10 * (e.x - 0.010);
    let furrow = (-(back / 0.0016).powi(2)).exp()
        * smooth(0.0075, 0.0105, e.x)
        * smooth(0.0215, 0.0150, e.x);
    lift -= 0.0006 * furrow;
    let hole = vec2((e.x - 0.0205) / 0.0021, (back - 0.0002) / 0.0008).length();
    lift -= 0.0030 * smooth(1.2, 0.5, hole);
    lift -= 0.0085 * smooth(1.02, 0.90, r);
    let dusk = vec3(0.062, 0.057, 0.050);
    colour = colour.lerp(dusk, (0.70 * pocket).max(0.45 * furrow));
    colour = colour.lerp(vec3(0.036, 0.032, 0.028), 0.75 * smooth(1.10, 1.02, r));
    colour = colour.lerp(Vec3::splat(0.02), smooth(1.15, 0.7, hole));
    // Underneath: nostrils with a flap, and the mouth, a bow.
    if f < 0.0 {
        let m = LIP + bow(round);
        let e = x - m;
        let there = smooth(0.69, 0.57, round) * smooth(0.10, 0.06, x);
        lift -= 0.0045 * there * (-(e / 0.0014).powi(2)).exp();
        lift += 0.0010 * there * (-((e - 0.0050) / 0.0030).powi(2)).exp();
        colour = colour.lerp(
            vec3(0.10, 0.045, 0.040),
            0.85 * there * (-(e / 0.0013).powi(2)).exp(),
        );
        // The nostril is a slit aslant, and from its inner end a pale lobe
        // hangs over it towards the mouth.
        let n = Vec2::from_angle(-0.7).rotate(vec2(x - 0.0275, z - 0.0190));
        let slit = vec2(n.x / 0.0014, n.y / 0.0042).length();
        lift -= 0.0030 * smooth(1.2, 0.5, slit);
        colour = colour.lerp(Vec3::splat(0.03), 0.8 * smooth(1.2, 0.6, slit));
        let lobe = vec2((n.x - 0.0030) / 0.0026, (n.y + 0.0004) / 0.0040).length();
        lift += 0.0022 * smooth(1.2, 0.2, lobe);
    }
    // Pores under the snout and the eye: fine dark dots, strewn.
    let around = vec2(x, (a - 0.5) * 0.11) * 460.0;
    let cell = around.floor();
    let jump = vec2(
        mix(cell.x * 1.37 + cell.y * 7.1),
        mix(cell.x * 5.3 - cell.y * 2.9 + side),
    );
    let pore = (around - cell - 0.5 + 0.38 * jump).length();
    if x < 0.09 && mix(cell.x * 3.1 + cell.y * 4.7) > 0.1 {
        let on = smooth(0.17, 0.08, pore)
            * smooth(0.09, 0.05, x)
            * smooth(0.012, 0.0, y)
            * smooth(1.6, 2.0, r);
        lift -= 0.00012 * on;
        colour *= 1.0 - 0.40 * on;
    }
    // The line along its side.
    let line = d - 0.40 - 0.05 * smooth(0.3, 0.0, x);
    colour *= 1.0 + 0.10 * (-(line / 0.012).powi(2)).exp() * smooth(0.09, 0.15, x);
    let n = vec2((top - low) * 0.5 * f.cos().max(0.0), wide * f.sin()).normalize_or(Vec2::X);
    (vec3(x, y + n.y * lift, (z + n.x * lift) * side), colour)
}

/// A fin with a leading and a trailing edge, each a drawn line from the root
/// to the tip.
#[allow(missing_debug_implementations)]
pub struct Blade<'a> {
    pub lead: &'a Line,
    pub trail: &'a Line,
    /// From the drawing to the place on the animal.
    pub put: &'a dyn Fn(Vec2) -> Vec3,
    pub out: Vec3,
    pub thick: f32,
    /// How much its rays show.
    pub rays: f32,
    /// Saddles run up into it.
    pub tint: &'a dyn Fn(Vec2, f32) -> Vec3,
}

fn curve(line: &Line, t: f32) -> Vec2 {
    let n = line.len() - 1;
    let x = (t * n as f32).clamp(0.0, n as f32 - 0.0001);
    let (i, f) = (x as usize, x.fract());
    let at = |k: isize| Vec2::from(line[(i as isize + k).clamp(0, n as isize) as usize]);
    let (a, p, q, b) = (at(-1), at(0), at(1), at(2));
    let (m, w) = ((q - a) * 0.5, (b - p) * 0.5);
    let (t2, t3) = (f * f, f * f * f);
    p * (2.0 * t3 - 3.0 * t2 + 1.0)
        + m * (t3 - 2.0 * t2 + f)
        + q * (3.0 * t2 - 2.0 * t3)
        + w * (t3 - t2)
}

impl Blade<'_> {
    /// A place on its left (1) or right (-1) face, `u` from the front edge to
    /// the rear one and `v` from root to tip.
    #[must_use]
    pub fn at(&self, side: f32, u: f32, v: f32) -> Vec3 {
        let q = self.drawn(u, v);
        // Round in front, thin behind; its rear edge is frayed.
        let t = self.thick
            * (1.0 - 0.80 * v)
            * (1.45 * u.sqrt() - 1.4 * u + 0.35 * u * u - 0.40 * u * u * u).max(0.0);
        let t = t * smooth(1.0, 0.96, v).max(0.1);
        let fray = 0.0011
            * (0.55 * noise(vec2(v * 23.0, self.thick * 900.0))
                + 0.30 * noise(vec2(v * 71.0, self.thick * 700.0)))
            * smooth(0.85, 1.0, u)
            * (2.2 - 1.2 * self.rays);
        let ray = 0.00018
            * self.rays
            * (v * 260.0 + 2.0 * noise(vec2(v * 30.0, 1.0))).sin()
            * smooth(0.35, 0.8, u);
        (self.put)(q + vec2(fray, 0.0)) + self.out * side * (t + ray * smooth(1.0, 0.8, u))
    }

    /// The colour of that place. Fins that lie flat are pale underneath.
    #[must_use]
    pub fn hue(&self, side: f32, u: f32, v: f32) -> Vec3 {
        let q = self.drawn(u, v);
        let c = (self.tint)(q, u);
        if side < 0.0 && self.out.y > 0.5 {
            let edge = smooth(0.80, 1.0, u.max(v)) + 0.15 * noise(q * 60.0);
            return vec3(0.62, 0.61, 0.58).lerp(c, 0.12 + 0.5 * edge.clamp(0.0, 1.0));
        }
        c
    }

    #[must_use]
    pub fn drawn(&self, u: f32, v: f32) -> Vec2 {
        curve(self.lead, v).lerp(curve(self.trail, v), u)
    }
}

/// Hands `put` every fin; those of the breast with the side they are on.
pub fn fins(mut put: impl FnMut(Option<f32>, &Blade)) {
    let hinge = Cell::new(None);
    let flat = |q: Vec2| vec3(q.x, q.y, 0.0);
    let dusk = |q: Vec2, u: f32| {
        let c = vec3(0.225, 0.213, 0.192).lerp(
            vec3(0.090, 0.082, 0.073),
            0.75 * pattern(q.x - 0.5 * (q.y - 0.055).max(0.0), 0.1, 0.0),
        );
        c.lerp(vec3(0.105, 0.098, 0.088), 0.6 * smooth(0.75, 1.0, u))
            * (1.0 + 0.10 * noise(q * 120.0))
    };
    let light = |q: Vec2, u: f32| {
        vec3(0.40, 0.385, 0.355).lerp(vec3(0.17, 0.15, 0.125), 0.7 * smooth(0.6, 1.0, u))
            * (1.0 + 0.12 * noise(q * 90.0))
    };
    let mut add = |lead: &Line,
                   trail: &Line,
                   at: &dyn Fn(Vec2) -> Vec3,
                   out: Vec3,
                   thick: f32,
                   tint: &dyn Fn(Vec2, f32) -> Vec3| {
        put(
            hinge.get(),
            &Blade {
                lead,
                trail,
                put: at,
                out,
                thick,
                rays: 1.0,
                tint,
            },
        );
    };
    // Two on the back, one under the tail, and the tail itself.
    add(
        &[
            [0.280, 0.040],
            [0.300, 0.062],
            [0.330, 0.085],
            [0.358, 0.0985],
            [0.382, 0.106],
            [0.398, 0.1055],
        ],
        &[
            [0.418, 0.040],
            [0.443, 0.0555],
            [0.420, 0.064],
            [0.409, 0.079],
            [0.405, 0.094],
            [0.401, 0.1035],
        ],
        &flat,
        Vec3::Z,
        0.0062,
        &dusk,
    );
    add(
        &[
            [0.595, 0.028],
            [0.612, 0.043],
            [0.640, 0.062],
            [0.664, 0.0745],
            [0.684, 0.0805],
            [0.695, 0.079],
        ],
        &[
            [0.695, 0.022],
            [0.722, 0.0330],
            [0.699, 0.041],
            [0.693, 0.054],
            [0.695, 0.067],
            [0.6965, 0.0765],
        ],
        &flat,
        Vec3::Z,
        0.0050,
        &dusk,
    );
    add(
        &[
            [0.655, -0.018],
            [0.672, -0.031],
            [0.690, -0.0425],
            [0.705, -0.0495],
            [0.714, -0.049],
        ],
        &[
            [0.712, -0.012],
            [0.738, -0.0205],
            [0.720, -0.0290],
            [0.716, -0.040],
            [0.7155, -0.0475],
        ],
        &flat,
        Vec3::Z,
        0.0034,
        &light,
    );
    let tail = |q: Vec2, u: f32| {
        let (top, low) = (along(BACK, q.x.min(1.0)), along(BELLY, q.x.min(1.0)));
        let d = ((top - q.y) / (top - low).max(0.016)).clamp(0.0, 1.0);
        hide(q.x.min(0.999), d * 0.60, 1.0) * (1.0 - 0.25 * smooth(0.8, 1.0, u))
    };
    add(
        &[
            [0.780, 0.006],
            [0.830, 0.016],
            [0.880, 0.026],
            [0.930, 0.034],
            [0.975, 0.045],
            [1.0, 0.050],
        ],
        &[
            [0.800, -0.012],
            [0.866, -0.046],
            [0.880, -0.020],
            [0.905, -0.002],
            [0.930, 0.008],
            [0.950, 0.015],
            [0.957, 0.021],
            [0.964, 0.012],
            [0.982, 0.013],
            [0.997, 0.026],
            [1.003, 0.044],
        ],
        &flat,
        Vec3::Z,
        0.0030,
        &tail,
    );
    // Breast and belly fins, in pairs; drawn flat, then hung on the side.
    for side in [1.0f32, -1.0] {
        hinge.set(Some(side));
        let breast = |q: Vec2| {
            let out = q.y;
            vec3(
                q.x,
                -0.026 - 0.36 * out - 0.9 * out * out,
                side * (0.034 + 0.92 * out - 1.2 * out * out),
            )
        };
        let up = vec3(0.0, 0.92, 0.38 * side).normalize();
        let top = |q: Vec2, u: f32| {
            let spot = smooth(0.30, 0.55, noise(q * 70.0 + 3.0));
            let c = vec3(0.225, 0.213, 0.192).lerp(vec3(0.110, 0.102, 0.090), 0.45 * spot);
            c.lerp(vec3(0.125, 0.115, 0.102), 0.6 * smooth(0.7, 1.0, u))
                .lerp(vec3(0.42, 0.40, 0.35), 0.25 * smooth(0.10, 0.0, q.y))
        };
        add(
            &[
                [0.162, -0.012],
                [0.178, 0.018],
                [0.202, 0.052],
                [0.228, 0.082],
                [0.250, 0.101],
                [0.262, 0.106],
            ],
            &[
                [0.232, -0.012],
                [0.262, 0.010],
                [0.250, 0.032],
                [0.254, 0.062],
                [0.264, 0.088],
                [0.2665, 0.102],
            ],
            &breast,
            up,
            0.0062,
            &top,
        );
        hinge.set(None);
        let belly = |q: Vec2| {
            let out = q.y;
            vec3(q.x, -0.036 - 0.50 * out, side * (0.012 + 0.80 * out))
        };
        add(
            &[
                [0.462, -0.010],
                [0.474, 0.012],
                [0.490, 0.030],
                [0.505, 0.041],
                [0.513, 0.042],
            ],
            &[
                [0.512, -0.010],
                [0.545, 0.006],
                [0.528, 0.018],
                [0.519, 0.030],
                [0.516, 0.039],
            ],
            &belly,
            up,
            0.0036,
            &light,
        );
    }
}

/// The middles of its eyes, left and right.
#[must_use]
pub fn eyes() -> [Vec3; 2] {
    [1.0f32, -1.0].map(|side| {
        let mut near = (f32::MAX, Vec3::ZERO);
        for k in 0..400 {
            let p = flank(LOOK.x, k as f32 / 400.0, side).0;
            let (top, low) = (along(BACK, p.x), along(BELLY, p.x));
            let f = ((p.y - (top + low) * 0.5) / ((top - low) * 0.5))
                .clamp(-1.0, 1.0)
                .asin();
            let z = along(WIDE, LOOK.x) * f.cos().max(0.0).powf(0.8);
            if (p.y - LOOK.y).abs() < near.0 {
                near = ((p.y - LOOK.y).abs(), vec3(LOOK.x, p.y, z * side));
            }
        }
        near.1 - Vec3::Z * side * (BALL - 0.0014)
    })
}

/// Colour of an eye in the direction `d` from its middle: a slit, level, in
/// gold and green.
#[must_use]
pub fn iris(d: Vec3) -> Vec3 {
    let rho = vec2(d.x, d.y / 0.72).length();
    let slit = vec2(d.x / 0.46, (d.y + 0.10 * d.x * d.x) / 0.105).length();
    let lines = 0.75 + 0.5 * noise(vec2(d.y.atan2(d.x) * 12.0, rho * 7.0)).abs();
    let gold = vec3(0.135, 0.115, 0.050) * lines;
    gold.lerp(Vec3::splat(0.006), smooth(1.12, 0.94, slit))
        .lerp(vec3(0.030, 0.028, 0.022), smooth(0.74, 0.88, rho))
}

/// From snout to tail tip, in millimetres: grown ones are 1.2 to 1.5 m.
const LONG: f32 = 1350.0;
/// Where its spine bends, back from the snout.
const JOINTS: [f32; 8] = [0.27, 0.38, 0.48, 0.58, 0.67, 0.76, 0.84, 0.92];

/// From the plan into the space of a game: ahead is +z, left +x.
fn set(p: Vec3) -> Vec3 {
    vec3(p.z, p.y, JOINTS[0] - p.x) * LONG
}

fn bones() -> Vec<Vec3> {
    let mut all: Vec<Vec3> = JOINTS
        .iter()
        .map(|&x| set(vec3(x, 0.5 * (along(BACK, x) + along(BELLY, x)), 0.0)))
        .collect();
    all.extend([1.0, -1.0].map(|side| set(vec3(0.195, -0.026, 0.034 * side))));
    all
}

fn lone(b: usize) -> Held {
    ([b as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// The body of one for a game, in metres, its middle at nought.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay::default();
    let lines = rows();
    let (across, rows) = (96usize, lines.len() - 1);
    for side in [1.0f32, -1.0] {
        let mut spots: Vec<Vec2> = (0..(across + 1) * (rows + 1))
            .map(|k| {
                let a = (k % (across + 1)) as f32 / across as f32;
                vec2(bent(lines[k / (across + 1)], a), a)
            })
            .collect();
        let hues = settle(across, &mut spots, |q| flank(q.x, q.y, side).1);
        let spot = |k: usize| (spots[k].x, spots[k].y);
        let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
            .map(|k| {
                let (x, a) = spot(k);
                let p = flank(x, a, side).0;
                (set(p), hues[k])
            })
            .collect();
        let out = |k: usize| {
            let (x, a) = spot(k);
            let f = (a - 0.5) * PI;
            vec3(side * f.cos() + 0.001 * side, f.sin(), smooth(0.04, 0.0, x)).normalize()
        };
        c.sheet(across, rows, &grid, out, [0.42, 0.0], |k| {
            spine_held(&JOINTS, spot(k).0)
        });
    }
    let start = set(Vec3::ZERO);
    fins(|breast, fin| {
        let (nu, nv) = (18usize, 26usize);
        for side in [1.0f32, -1.0] {
            let spot = |k: usize| {
                let u = (k % (nu + 1)) as f32 / nu as f32;
                (u * u * (1.6 - 0.6 * u), (k / (nu + 1)) as f32 / nv as f32)
            };
            let grid: Vec<(Vec3, Vec3)> = (0..(nu + 1) * (nv + 1))
                .map(|k| {
                    let (u, v) = spot(k);
                    (set(fin.at(side, u, v)), fin.hue(side, u, v))
                })
                .collect();
            let out = (set(fin.out * side) - start).normalize();
            c.sheet(
                nu,
                nv,
                &grid,
                |_| out,
                [0.42, 0.0],
                |k| match breast {
                    Some(side) => lone(JOINTS.len() + usize::from(side < 0.0)),
                    None => spine_held(&JOINTS, JOINTS[0] - grid[k].0.z / LONG),
                },
            );
        }
    });
    for (at, side) in eyes().into_iter().zip([1.0f32, -1.0]) {
        let gaze = vec3(-0.12, 0.0, side).normalize() * BALL;
        let far = |d: Vec3| set(at + d) - set(at);
        Orbit {
            who: AnimalEye::LeopardShark,
            bone: 0,
            at: set(at),
            gaze: far(gaze),
            nose: far(Vec3::NEG_X),
            clear: 0.82,
            open: vec2(0.96, 0.47),
            oval: false,
            reach: 0.80,
            dark: 0.08,
            edge: vec3(0.030, 0.026, 0.022),
        }
        .fit(&mut c);
    }
    c.done(&bones())
}

/// How it goes: always on, in one long wave, its breast fins held out.
#[must_use]
pub fn swimmer(at: Vec3, yaw: f32, time: f32) -> Swimmer {
    let stroke = Stroke {
        fast: 1.7,
        slow: 0.45,
        rate: 2.2,
        sweep: 1.5,
        lag: 0.70,
        row: 0.0,
        turn: 1.1,
        rises: false,
    };
    let rest = bones().into_iter().map(|p| p * 0.001).collect();
    Swimmer::new(stroke, rest, at, yaw, time).by(&water::LEOPARD_SHARK, LONG * 0.001, &JOINTS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_swims_to_its_places_and_holds_together() {
        crate::swim::try_out(swimmer(vec3(1.0, 0.0, 1.0), 2.0, 0.3), 8.0);
    }

    #[test]
    fn its_body_is_whole() {
        crate::swim::look_over(&grow(), &swimmer(Vec3::ZERO, 0.0, 0.0).pose(), 1.35);
    }
}
