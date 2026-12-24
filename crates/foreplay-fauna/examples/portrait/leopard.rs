//! A leopard shark over rippled sand and eelgrass. Outline, fins and the order
//! of its saddles and spots are measured on a photograph of a stranded one
//! (iNaturalist, CC0). One unit is its length from snout to tail tip.

pub use crate::garibaldi::along as level;
use crate::garibaldi::{along, noise, ripple};
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 1;
const FIN: u16 = 2;
pub const SAND: u16 = 4;
pub const GRASS: u16 = 5;
const EYE: u16 = 6;

type Line = [[f32; 2]];

const BACK: &Line = &[
    [0.0, 0.0002],
    [0.010, 0.017],
    [0.035, 0.030],
    [0.075, 0.041],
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
    [0.014, -0.014],
    [0.040, -0.025],
    [0.08, -0.034],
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
    [0.008, 0.019],
    [0.025, 0.034],
    [0.055, 0.047],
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
const SADDLES: [[f32; 3]; 17] = [
    [0.082, 0.0060, 0.42],
    [0.116, 0.0110, 0.60],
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
const SPOTS: [[f32; 3]; 21] = [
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

const LOOK: Vec2 = vec2(0.060, 0.0085);
const BALL: f32 = 0.0088;

/// It swims in one long bend that grows towards the tail.
fn swim(p: Vec3) -> Vec3 {
    let wide = |x: f32| (0.010 - 0.020 * x + 0.085 * x * x) * (x * TAU * 0.92 + 2.0).sin();
    let turn = (wide(p.x + 0.002) - wide(p.x - 0.002)) / 0.004;
    let side = vec2(-turn, 1.0).normalize();
    vec3(p.x + side.x * p.z, p.y, wide(p.x) + side.y * p.z)
}

fn mix(p: f32) -> f32 {
    noise(vec2(p * 311.0, 4.0))
}

/// Darkness of the pattern: saddles with pale hearts, and spots.
fn pattern(x: f32, d: f32, side: f32) -> f32 {
    let q = vec2(x * 90.0, d * 7.0 + side * 3.0);
    let warp = 0.0032 * noise(q) + 0.0014 * noise(q * 2.9);
    let mut dark: f32 = 0.0;
    for [at, half, low] in SADDLES {
        let own = mix(at + 0.01 * side);
        let at = at + 0.004 * side * own;
        let low = low * (1.0 + 0.10 * own);
        // Narrow at the waist, a blot at its lower end.
        let half = half * (0.80 + 0.32 * smooth(0.45, 0.85, d / low) - 0.10 * smooth(0.0, 0.3, d));
        let e = (x - at + warp).abs() - half;
        let e = e.max((d - low) * 0.045 + warp);
        let on = smooth(0.0022, -0.0022, e);
        let heart = smooth(-0.35 * half, -0.95 * half, e) * smooth(0.008, 0.014, half);
        dark = dark.max(on * (1.0 - 0.42 * heart));
    }
    for [at, down, r] in SPOTS {
        let at = at + 0.006 * side * mix(at * 1.7);
        let deep = along(BACK, x) - along(BELLY, x);
        let e = vec2(x - at + warp, (d - down) * deep * 1.15).length() - r;
        dark = dark.max(0.95 * smooth(0.0022, -0.0022, e));
    }
    dark
}

/// Colour of the hide, `d` from the back 0 to the belly 1.
fn hide(x: f32, d: f32, side: f32) -> Vec3 {
    let p = vec2(x * 60.0, d * 5.0 + 9.0 * side);
    let grey = vec3(0.215, 0.180, 0.128) * (1.0 + 0.14 * noise(p) + 0.08 * noise(p * 4.0));
    let silver = vec3(0.375, 0.335, 0.265);
    let white = vec3(0.70, 0.68, 0.63);
    let pale = d + 0.05 * noise(p * 1.4 + 4.0);
    let c = grey
        .lerp(silver, smooth(0.30, 0.66, pale))
        .lerp(white, smooth(0.66, 0.84, pale));
    let ink = vec3(0.046, 0.037, 0.029);
    c.lerp(
        ink,
        0.86 * pattern(x, d, side) * smooth(0.055, 0.085, x) * smooth(0.92, 0.80, d),
    )
}

/// The hide with its lifts, `a` from belly 0 to back 1.
fn flank(x: f32, a: f32, side: f32) -> (Vec3, Vec3) {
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
        let at = 0.142 + 0.0092 * k - 5.0 * (y + 0.012).powi(2);
        let e = x - at - 0.0004 * noise(vec2(y * 160.0, 3.0 * k));
        let there = smooth(0.004 - 0.001 * k, -0.002, y) * smooth(-0.031 + 0.0012 * k, -0.025, y);
        lift += there
            * (0.0011 * smooth(-0.008, -0.0006, e) * smooth(0.0002, -0.0004, e)
                - 0.0016 * (-((e - 0.0007) / 0.0007).powi(2)).exp());
        colour = colour.lerp(
            vec3(0.050, 0.030, 0.026),
            0.65 * there * (-((e - 0.0007) / 0.0008).powi(2)).exp(),
        );
    }
    let q = vec2(x, y);
    // The eye: long, with a fold under it, and the small hole behind.
    let e = (q - LOOK) / vec2(1.0, 0.62);
    let r = e.length();
    lift += 0.0016 * (-((r - 0.0105) / 0.0028).powi(2)).exp();
    lift -= 0.0075 * smooth(0.0086, 0.0066, r);
    lift -= 0.0006 * (-((r - 0.0150) / 0.0014).powi(2)).exp() * smooth(0.0, -0.004, q.y - LOOK.y);
    colour = colour.lerp(vec3(0.055, 0.047, 0.038), 0.8 * smooth(0.0105, 0.0085, r));
    let hole = (q - LOOK - vec2(0.0195, 0.0005)).length();
    lift -= 0.0030 * smooth(0.0022, 0.0010, hole);
    colour = colour.lerp(Vec3::splat(0.02), smooth(0.0022, 0.0012, hole));
    // Underneath: nostrils with a flap, and the mouth, a bow.
    if f < 0.0 {
        let m = 0.046 + 0.026 * (z / wide.max(1e-4)).powf(1.8);
        let e = x - m;
        let there = smooth(0.93, 0.80, round) * smooth(0.10, 0.06, x);
        lift -= 0.0045 * there * (-(e / 0.0014).powi(2)).exp();
        lift += 0.0010 * there * (-((e - 0.0050) / 0.0030).powi(2)).exp();
        colour = colour.lerp(
            vec3(0.10, 0.045, 0.040),
            0.85 * there * (-(e / 0.0013).powi(2)).exp(),
        );
        let n = vec2(x - 0.027, z - 0.021);
        lift -= 0.0035 * smooth(0.0042, 0.0022, n.length());
        lift += 0.0016 * smooth(0.0030, 0.0012, (n - vec2(0.0024, -0.0012)).length());
        colour = colour.lerp(Vec3::splat(0.03), 0.8 * smooth(0.0040, 0.0022, n.length()));
    }
    // Pores round the snout.
    let p = vec2(x, y) * 330.0;
    let pore = (p - p.floor() - 0.5).length();
    let some = noise(p.floor() * 1.7) > 0.45;
    if some && x < 0.09 {
        lift -= 0.0004 * smooth(0.22, 0.10, pore);
        colour *= 1.0 - 0.35 * smooth(0.22, 0.10, pore);
    }
    // The line along its side.
    let line = d - 0.40 - 0.05 * smooth(0.3, 0.0, x);
    colour *= 1.0 + 0.10 * (-(line / 0.012).powi(2)).exp() * smooth(0.09, 0.15, x);
    let n = vec2((top - low) * 0.5 * f.cos().max(0.0), wide * f.sin()).normalize_or(Vec2::X);
    (vec3(x, y + n.y * lift, (z + n.x * lift) * side), colour)
}

/// A fin with a leading and a trailing edge, each a drawn line from the root
/// to the tip.
struct Blade<'a> {
    lead: &'a Line,
    trail: &'a Line,
    /// From the drawing to the place on the animal.
    put: &'a dyn Fn(Vec2) -> Vec3,
    out: Vec3,
    thick: f32,
    /// Saddles run up into it.
    tint: &'a dyn Fn(Vec2, f32) -> Vec3,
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

fn blade(tris: &mut Vec<Tri>, f: &Blade) {
    for side in [1.0f32, -1.0] {
        let at = |u: f32, v: f32| {
            let q = curve(f.lead, v).lerp(curve(f.trail, v), u);
            // Round in front, thin behind; its rear edge is frayed.
            let t = f.thick
                * (1.0 - 0.80 * v)
                * (1.45 * u.sqrt() - 1.4 * u + 0.35 * u * u - 0.40 * u * u * u).max(0.0);
            let t = t * smooth(1.0, 0.96, v).max(0.1);
            let fray = 0.0011 * noise(vec2(v * 90.0, f.thick * 900.0)) * smooth(0.85, 1.0, u);
            let ray = 0.00018
                * (v * 260.0 + 2.0 * noise(vec2(v * 30.0, 1.0))).sin()
                * smooth(0.35, 0.8, u);
            swim((f.put)(q + vec2(fray, 0.0)) + f.out * side * (t + ray * smooth(1.0, 0.8, u)))
        };
        sheet(tris, FIN, 110, 160, |u, v| {
            let u = u * u;
            let e = 0.003;
            let du = at((u + e).min(1.0), v) - at((u - e).max(0.0), v);
            let dv = at(u, (v + e).min(1.0)) - at(u, (v - e).max(0.0));
            let n = du.cross(dv).normalize_or(f.out * side);
            let n = if n.dot(f.out * side) < 0.0 { -n } else { n };
            let q = curve(f.lead, v).lerp(curve(f.trail, v), u);
            let mut c = corner(at(u, v), n, (f.tint)(q, u));
            c.uv = vec2(u, v);
            c
        });
    }
}

pub struct Leopard {
    pub tris: Vec<Tri>,
    eye: [Vec3; 2],
}

impl Leopard {
    pub fn new(rng: &mut Rng) -> Self {
        let mut tris = Vec::new();
        for side in [1.0f32, -1.0] {
            sheet(&mut tris, SKIN, 1500, 420, |u, a| {
                let x = u.powf(1.35);
                let at = |x: f32, a: f32| swim(flank(x, a, side).0);
                let (e, g) = (0.00035, 0.0012);
                let dx = at((x + e).min(1.0), a) - at((x - e).max(0.0), a);
                let da = at(x, (a + g).min(1.0)) - at(x, (a - g).max(0.0));
                let n = (dx.cross(da) * side).normalize_or(Vec3::Y);
                let (p, colour) = flank(x, a, side);
                let mut c = corner(swim(p), n, colour);
                c.uv = vec2(x, a);
                c
            });
        }
        let mut eye = [Vec3::ZERO; 2];
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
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
            let at = near.1 - Vec3::Z * side * (BALL - 0.0008);
            eye[i] = at;
            sheet(&mut tris, EYE + 16 * i as u16, 60, 40, |u, v| {
                let d = vec3(
                    (u * TAU).cos() * (v * PI).sin(),
                    (v * PI).cos(),
                    (u * TAU).sin() * (v * PI).sin(),
                );
                corner(swim(at + d * BALL), d, d)
            });
        }
        let flat = |q: Vec2| vec3(q.x, q.y, 0.0);
        let dusk = |q: Vec2, u: f32| {
            let c = vec3(0.250, 0.220, 0.172).lerp(
                vec3(0.105, 0.092, 0.076),
                0.75 * pattern(q.x - 0.5 * (q.y - 0.055).max(0.0), 0.1, 0.0),
            );
            c.lerp(vec3(0.115, 0.100, 0.085), 0.6 * smooth(0.75, 1.0, u))
                * (1.0 + 0.10 * noise(q * 120.0))
        };
        let light = |q: Vec2, u: f32| {
            vec3(0.40, 0.375, 0.32).lerp(vec3(0.17, 0.15, 0.125), 0.7 * smooth(0.6, 1.0, u))
                * (1.0 + 0.12 * noise(q * 90.0))
        };
        let mut add = |lead: &Line,
                       trail: &Line,
                       put: &dyn Fn(Vec2) -> Vec3,
                       out: Vec3,
                       thick: f32,
                       tint: &dyn Fn(Vec2, f32) -> Vec3| {
            blade(
                &mut tris,
                &Blade {
                    lead,
                    trail,
                    put,
                    out,
                    thick,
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
                let c = vec3(0.250, 0.220, 0.172).lerp(vec3(0.085, 0.075, 0.063), 0.65 * spot);
                c.lerp(vec3(0.13, 0.112, 0.095), 0.6 * smooth(0.7, 1.0, u))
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
        bottom(&mut tris, rng);
        Self { tris, eye }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let make = |colour: Vec3, through: Vec3, rough: f32, gloss: f32, n: Vec3| {
            Some(Matter {
                colour,
                through,
                rough,
                gloss,
                n,
                film: Vec2::ZERO,
            })
        };
        let net = 0.66 + 0.80 * ripple(c.p * 2.2) * smooth(-0.1, 0.8, c.n.y);
        match kind {
            SKIN | FIN => {
                // Skin of tiny teeth: a sheen that runs along it.
                let q = if kind == SKIN {
                    vec2(c.uv.x * 900.0, c.uv.y * 260.0)
                } else {
                    c.uv * 180.0
                };
                let near = smooth(0.0012, 0.0002, fine);
                let g = vec3(noise(q * vec2(1.0, 2.0)), noise(q + 9.0), noise(q + 23.0))
                    * (0.05 + 0.13 * near);
                let grain = 1.0 + 0.10 * near * noise(q * 1.3 + 5.0) + 0.05 * noise(q * 0.3);
                let thin = if kind == FIN {
                    smooth(0.55, 1.0, c.uv.x) * 0.30
                } else {
                    0.0
                };
                make(
                    c.colour * net * grain,
                    c.colour * thin * net,
                    0.42,
                    0.034,
                    (c.n + g).normalize(),
                )
            }
            SAND | GRASS => ground(kind, c, fine),
            _ => {
                let i = usize::from((kind - EYE) / 16);
                let _ = self.eye[i];
                // The way out from the ball is kept in its colour.
                let d = c.colour;
                let q = vec2(d.x, d.y);
                let rho = vec2(q.x, q.y / 0.72).length();
                // A slit, level, in gold and green.
                let slit = vec2(q.x / 0.46, (q.y + 0.10 * q.x * q.x) / 0.105).length();
                let lines = 0.75 + 0.5 * noise(vec2(q.y.atan2(q.x) * 12.0, rho * 7.0)).abs();
                let gold = vec3(0.135, 0.115, 0.050) * lines;
                let colour = gold
                    .lerp(Vec3::splat(0.006), smooth(1.12, 0.94, slit))
                    .lerp(vec3(0.030, 0.028, 0.022), smooth(0.74, 0.88, rho));
                make(colour, Vec3::ZERO, 0.06, 0.040, c.n)
            }
        }
    }
}

/// What the sand and the eelgrass of [`bottom`] are made of.
pub fn ground(kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
    let (colour, through, rough, gloss, n) = if kind == SAND {
        let p = vec2(c.p.x, c.p.z);
        let near = smooth(0.004, 0.0006, fine);
        let k = noise(p * 900.0);
        let g = vec3(k, 0.0, noise(p * 900.0 + 31.0)) * 0.35 * near;
        let speck = 1.0 + near * 0.45 * k + 0.10 * noise(p * 60.0);
        let colour = c.colour * speck * (0.66 + 0.74 * ripple(c.p * 2.2));
        (colour, Vec3::ZERO, 0.8, 0.025, (c.n + g).normalize())
    } else {
        let net = 0.66 + 0.80 * ripple(c.p * 2.2) * smooth(-0.1, 0.8, c.n.y);
        (c.colour * net, c.colour * 0.7, 0.45, 0.028, c.n)
    };
    Some(Matter {
        colour,
        through,
        rough,
        gloss,
        n,
        film: Vec2::ZERO,
    })
}

/// Sand in ripples, with shells, and eelgrass further back.
pub fn bottom(tris: &mut Vec<Tri>, rng: &mut Rng) {
    let high = |p: Vec2| {
        let bend = p + vec2(noise(p * 1.7), noise(p * 1.7 + 5.0)) * 0.16;
        let wave = (bend.x * 0.85 + bend.y * 0.52) * TAU / 0.105;
        let crest = 0.5 + 0.5 * wave.sin();
        -0.225
            + 0.016 * crest.powf(1.5) * (0.75 + 0.35 * noise(p * 2.6))
            + 0.030 * noise(p * 0.9)
            + 0.0020 * noise(p * 26.0)
            + 0.0008 * noise(p * 90.0)
    };
    let place = |u: f32, v: f32| {
        let far = |t: f32| (t * 2.0 - 1.0) * (0.55 + 5.2 * (t * 2.0 - 1.0).powi(4));
        vec2(0.5 + far(u), -0.3 + far(v))
    };
    sheet(tris, SAND, 1300, 1300, |u, v| {
        let p = place(u, v);
        let e = 0.0014;
        let n = vec3(
            high(p - Vec2::X * e) - high(p + Vec2::X * e),
            2.0 * e,
            high(p - Vec2::Y * e) - high(p + Vec2::Y * e),
        );
        let dark = smooth(0.2, 0.9, noise(p * 5.0 + 2.0)) * 0.25;
        corner(
            vec3(p.x, high(p), p.y),
            n.normalize(),
            vec3(0.27, 0.215, 0.140) * (1.0 - dark),
        )
    });
    for _ in 0..5200 {
        let at = vec2(0.5 + (rng.next() - 0.5) * 7.0, -0.75 - 4.5 * rng.next());
        if noise(at * 1.1 + 3.0) + 0.35 * noise(at * 3.0) < 0.02 + 0.5 * smooth(-1.3, -0.7, at.y) {
            continue;
        }
        let long = 0.28 + 0.42 * rng.next();
        let a = rng.next() * TAU;
        let side = vec3(a.cos(), 0.0, a.sin());
        let lean = vec3(
            0.35 + 0.25 * noise(at * 2.0),
            0.0,
            0.18 * noise(at * 2.0 + 9.0),
        ) + (vec3(rng.next(), 0.0, rng.next()) - 0.5) * 0.30;
        let (turn, tint) = (rng.next() * TAU, 0.6 + 0.8 * rng.next());
        let base = vec3(at.x, high(at) - 0.004, at.y);
        sheet(tris, GRASS, 1, 14, |u, v| {
            let mid = base
                + (Vec3::Y * v * (1.0 - 0.18 * v)
                    + lean * v * v
                    + vec3(side.z, 0.0, side.x) * 0.05 * (v * 7.0 + turn).sin() * v)
                    * long;
            let w = 0.0042 * smooth(1.0, 0.85, v).max(0.15);
            let n = (side.cross(Vec3::Y) + Vec3::Y * 0.3).normalize();
            corner(
                mid + side * w * (u * 2.0 - 1.0),
                n,
                vec3(0.085, 0.150, 0.030).lerp(vec3(0.17, 0.16, 0.055), 0.6 * v) * tint,
            )
        });
    }
    // Bits of shell.
    for _ in 0..260 {
        let at = vec2(
            0.5 + (rng.next() - 0.5) * 2.6,
            -0.2 + (rng.next() - 0.5) * 2.2,
        );
        let r = 0.003 + 0.006 * rng.next() * rng.next();
        let (a, b) = (rng.next() * TAU, 0.3 + 0.7 * rng.next());
        let base = vec3(at.x, high(at) + 0.0004, at.y);
        let shade = 0.6 + 0.6 * rng.next();
        sheet(tris, SAND, 14, 6, |u, v| {
            let t = u * TAU;
            let d = vec3(t.cos(), 0.0, t.sin() * b) * v * r;
            let d = vec3(
                d.x * a.cos() - d.z * a.sin(),
                0.30 * r * (1.0 - v * v),
                d.x * a.sin() + d.z * a.cos(),
            );
            corner(
                base + d,
                (d * vec3(0.9, 1.0, 0.9) + Vec3::Y * r * 0.7).normalize(),
                vec3(0.62, 0.56, 0.48) * shade,
            )
        });
    }
}
