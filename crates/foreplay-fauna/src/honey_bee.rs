//! A honey bee for the game and for its portrait, in millimetres. In the plan
//! it looks along +x, its left is +z; its middle is the middle of the chest.
//! Proportions and colours follow measured photographs (iNaturalist, CC0).

use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::gait::{Effort, Pose};
use crate::moon_jelly::Clear;
use crate::shape::{both, cut, egg, flow, join, luck, nets, noise};
use crate::toucan::trail;
use crate::wing::{Clay, Held};
use bevy_math::{Mat3, Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// Brown black, chestnut, amber.
pub const PITCH: Vec3 = vec3(0.0130, 0.0085, 0.0062);
pub const RUST: Vec3 = vec3(0.105, 0.030, 0.0085);
pub const AMBER: Vec3 = vec3(0.400, 0.140, 0.022);
pub const GOLD: Vec3 = vec3(0.420, 0.260, 0.095);
pub const TONGUE: Vec3 = vec3(0.180, 0.026, 0.005);
pub const STRAW: Vec3 = vec3(0.620, 0.480, 0.270);

const FACE: Vec3 = vec3(2.62, -0.62, 0.0);

/// The head's own frame: forward out of the face, up, left.
#[must_use]
pub fn turned() -> Mat3 {
    let f = vec3(0.84, -0.54, 0.0).normalize();
    Mat3::from_cols(f, vec3(-f.y, f.x, 0.0), Vec3::Z)
}

#[must_use]
pub fn face(p: Vec3) -> Vec3 {
    turned().transpose() * (p - FACE)
}

#[must_use]
pub fn head(p: Vec3) -> f32 {
    let q = face(p);
    let m = both(q);
    let mut d = egg(q - vec3(0.0, 0.18, 0.0), vec3(0.78, 1.38, 1.70));
    d = join(
        d,
        egg(q - vec3(0.10, -0.90, 0.0), vec3(0.62, 0.86, 0.98)),
        0.55,
    );
    // The shield over the mouth, its lip, and the rise between the feelers.
    d = join(
        d,
        egg(q - vec3(0.52, -0.80, 0.0), vec3(0.27, 0.52, 0.64)),
        0.07,
    );
    d = join(
        d,
        egg(q - vec3(0.42, -1.42, 0.0), vec3(0.24, 0.20, 0.46)),
        0.05,
    );
    d = join(
        d,
        egg(q - vec3(0.60, 0.02, 0.0), vec3(0.24, 0.34, 0.30)),
        0.16,
    );
    let pit = (m - vec3(0.80, 0.12, 0.27)).length() - 0.155;
    d = cut(d, pit, 0.05);
    let line = (m.z - 0.012).max(q.y - 1.1).max(0.36 - q.y).max(-d - 0.035);
    cut(d, line, 0.03)
}

#[must_use]
pub fn chest(p: Vec3) -> f32 {
    let m = both(p);
    let mut d = egg(p, vec3(2.05, 1.88, 1.92));
    // Collar, shield, and the little shield behind it.
    d = join(
        d,
        egg(p - vec3(1.45, 0.05, 0.0), vec3(0.72, 1.20, 1.42)),
        0.20,
    );
    d = join(
        d,
        egg(p - vec3(-1.28, 1.16, 0.0), vec3(0.62, 0.46, 1.22)),
        0.10,
    );
    d = join(
        d,
        egg(p - vec3(-1.70, -0.15, 0.0), vec3(0.62, 1.05, 1.25)),
        0.20,
    );
    d = join(
        d,
        egg(m - vec3(0.55, 0.94, 1.72), vec3(0.42, 0.24, 0.27)),
        0.05,
    );
    // Neck and waist.
    d = join(
        d,
        egg(p - vec3(2.25, -0.35, 0.0), vec3(0.55, 0.42, 0.45)),
        0.15,
    );
    join(
        d,
        egg(p - vec3(-2.30, -0.42, 0.0), vec3(0.45, 0.30, 0.34)),
        0.15,
    )
}

#[must_use]
pub fn bow(line: &[Vec3], t: f32) -> Vec3 {
    let n = line.len() - 1;
    let x = (t * n as f32).clamp(0.0, n as f32 - 0.001);
    let (i, f) = (x as usize, x.fract());
    let get = |k: isize| line[(i as isize + k).clamp(0, n as isize) as usize];
    let [p, q, r, s] = [get(-1), get(0), get(1), get(2)];
    ((q * 2.0)
        + (r - p) * f
        + (p * 2.0 - q * 5.0 + r * 4.0 - s) * f * f
        + (q * 3.0 - p - r * 3.0 + s) * f * f * f)
        * 0.5
}

#[must_use]
pub fn level(line: &[[f32; 2]], x: f32) -> f32 {
    let i = line.partition_point(|p| p[0] < x).clamp(1, line.len() - 1);
    let (a, b) = (line[i - 1], line[i]);
    let t = ((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    a[1] + (b[1] - a[1]) * t
}

/// Where the rings of the hind body end.
pub const RINGS: [f32; 7] = [0.0, 0.185, 0.350, 0.515, 0.670, 0.815, 1.0];

/// Which ring, and how far along it.
#[must_use]
pub fn ring(v: f32) -> (usize, f32) {
    let i = RINGS.partition_point(|&r| r <= v).clamp(1, 6);
    (i - 1, (v - RINGS[i - 1]) / (RINGS[i] - RINGS[i - 1]))
}

/// The hind body: `u` round from the back, `v` from waist to sting.
#[must_use]
pub fn rear(u: f32, v: f32) -> Vec3 {
    const LINE: [Vec3; 6] = [
        vec3(-2.25, -0.42, 0.0),
        vec3(-3.45, -0.42, 0.0),
        vec3(-4.75, -0.78, 0.0),
        vec3(-6.05, -1.36, 0.0),
        vec3(-7.30, -2.10, 0.0),
        vec3(-8.45, -3.00, 0.0),
    ];
    const SIZE: &[[f32; 2]] = &[
        [0.0, 0.25],
        [0.03, 0.62],
        [0.08, 1.16],
        [0.15, 1.56],
        [0.25, 1.82],
        [0.38, 1.93],
        [0.52, 1.88],
        [0.65, 1.68],
        [0.77, 1.30],
        [0.87, 0.84],
        [0.95, 0.38],
        [1.0, 0.03],
    ];
    let at = bow(&LINE, v);
    let way = (bow(&LINE, (v + 0.02).min(1.0)) - bow(&LINE, (v - 0.02).max(0.0))).normalize();
    let up = Vec3::Z.cross(way);
    let up = if up.y < 0.0 { -up } else { up };
    let soft = |x: f32| level(SIZE, x.clamp(0.0, 1.0));
    let size = (soft(v - 0.03) + soft(v) * 2.0 + soft(v + 0.03)) / 4.0;
    let (k, s) = ring(v);
    // Each ring slides over the next: its rear edge stands proud.
    let edge = if k < 5 { 0.075 * s.powi(3) } else { 0.0 };
    let a = u * TAU;
    let below = smooth(0.1, -0.35, a.cos());
    let r = (size * (1.0 - 0.10 * below) + edge) * smooth(0.0, 0.01, v).max(0.3);
    // Back plates lap over belly plates at the side.
    let lap = 0.045 * smooth(-0.44, -0.40, a.cos());
    at + up * a.cos() * (r + lap) + Vec3::Z * a.sin() * (r * 1.05 + lap)
}

#[must_use]
pub fn banded(u: f32, v: f32) -> Vec3 {
    let (k, s) = ring(v);
    let a = u * TAU;
    let n = noise(vec3(a.cos() * 2.0, a.sin() * 2.0, v * 9.0));
    let dark = [0.90, 0.70, 0.60, 0.46, 0.10, -0.2][k] + 0.045 * n - 0.05 * a.cos().max(0.0);
    let mut c = AMBER.lerp(vec3(0.28, 0.080, 0.014), smooth(0.0, 0.8, s));
    c = c.lerp(PITCH, smooth(dark - 0.05, dark + 0.05, s));
    // The rim of a ring is clear horn.
    c = c.lerp(vec3(0.20, 0.080, 0.022), 0.75 * smooth(0.90, 0.985, s));
    c.lerp(vec3(0.16, 0.070, 0.020), 0.6 * smooth(-0.25, -0.6, a.cos()))
}

/// Joints of the left legs from hip to claw, about the middle of the chest.
const LEGS: [[Vec3; 6]; 3] = [
    [
        vec3(0.95, -1.30, 0.70),
        vec3(1.55, -1.85, 1.35),
        vec3(2.85, -1.10, 2.45),
        vec3(3.95, -2.30, 2.65),
        vec3(4.60, -2.95, 2.55),
        vec3(5.35, -3.30, 2.60),
    ],
    [
        vec3(-0.10, -1.55, 0.85),
        vec3(-0.05, -2.05, 1.60),
        vec3(0.35, -1.10, 3.35),
        vec3(0.75, -2.30, 4.75),
        vec3(0.90, -3.10, 5.60),
        vec3(1.10, -3.75, 6.35),
    ],
    [
        vec3(-1.10, -1.45, 0.85),
        vec3(-1.50, -2.00, 1.50),
        vec3(-2.75, -1.25, 2.95),
        vec3(-4.75, -2.55, 4.05),
        vec3(-6.05, -3.75, 4.55),
        vec3(-6.95, -4.55, 5.05),
    ],
];

const THIGH: &[[f32; 2]] = &[
    [0.0, 0.13],
    [0.15, 0.24],
    [0.5, 0.30],
    [0.85, 0.22],
    [1.0, 0.15],
];
const SHIN: &[[f32; 2]] = &[[0.0, 0.12], [0.2, 0.17], [0.7, 0.235], [1.0, 0.19]];
const BROAD: &[[f32; 2]] = &[
    [0.0, 0.11],
    [0.15, 0.16],
    [0.6, 0.30],
    [0.92, 0.37],
    [1.0, 0.33],
];
const BRUSH: &[[f32; 2]] = &[
    [0.0, 0.25],
    [0.12, 0.34],
    [0.55, 0.34],
    [0.9, 0.25],
    [1.0, 0.18],
];
const BELL: &[[f32; 2]] = &[[0.0, 0.055], [0.5, 0.085], [1.0, 0.125]];
/// One stiff piece of a leg.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub ends: [Vec3; 2],
    /// Thickness along it.
    pub size: &'static [[f32; 2]],
    /// How wide, how flat.
    pub shape: [f32; 2],
    pub bend: f32,
    pub colour: Vec3,
}

impl Piece {
    #[must_use]
    pub fn at(&self, u: f32, v: f32) -> Vec3 {
        let [a, b] = self.ends;
        let way = (b - a).normalize();
        let side = way.cross(vec3(0.0, 0.25, 1.0)).normalize();
        let out = side.cross(way);
        let r = level(self.size, v) * (1.0 - (2.0 * v - 1.0).abs().powi(24)).max(0.0).sqrt();
        let (s, c) = (u * TAU).sin_cos();
        a + way * a.distance(b) * v
            + side * (c * r * self.shape[0] + self.bend * (v * PI).sin())
            + out * s * r * self.shape[1]
    }

    /// The colour there, and the middle of the piece.
    #[must_use]
    pub fn dye(&self, v: f32) -> (Vec3, Vec3) {
        let ends = smooth(0.12, 0.0, v).max(smooth(0.90, 1.0, v));
        (
            self.colour.lerp(RUST, 0.7 * ends),
            self.ends[0].lerp(self.ends[1], v),
        )
    }
}

/// A leg: its joints, its pieces from hip to foot, and its two claws.
#[derive(Clone, Debug)]
pub struct Leg {
    pub p: Vec<Vec3>,
    pub pieces: Vec<Piece>,
    pub claws: [[Vec3; 4]; 2],
}

/// Leg `i` from the front on side `s`, its foot set `own` aside.
#[must_use]
pub fn leg(i: usize, s: f32, own: Vec3) -> Leg {
    let p: Vec<Vec3> = LEGS[i]
        .iter()
        .enumerate()
        .map(|(k, &p)| (p + own * (k as f32 / 3.0).min(1.0)) * vec3(1.0, 1.0, s))
        .collect();
    let piece = |a: Vec3, b: Vec3, size, shape, bend, colour| Piece {
        ends: [a, b],
        size,
        shape,
        bend,
        colour,
    };
    let (shin, broad) = if i == 2 {
        (BROAD, [1.25, 0.46])
    } else {
        (SHIN, [1.0, 0.8])
    };
    let (toe, flat) = if i == 2 {
        (BRUSH, [1.15, 0.45])
    } else {
        (SHIN, [0.72, 0.6])
    };
    let mut pieces = vec![
        piece(p[0], p[1], THIGH, [1.35, 1.25], 0.0, PITCH),
        piece(p[1], p[2], THIGH, [1.05, 0.95], 0.06, PITCH),
        piece(p[2], p[3], shin, broad, 0.05, PITCH * 1.2),
        piece(p[3], p[4], toe, flat, 0.0, RUST * 0.45),
    ];
    let mut a = p[4];
    let way = p[5] - p[4];
    for k in 0..4 {
        let b = p[4] + way * ((k + 1) as f32 / 4.0) + Vec3::Y * 0.10 * ((k + 1) as f32 * 0.8).sin();
        pieces.push(piece(a, b, BELL, [1.0, 0.8], 0.0, RUST * 0.8));
        a = b;
    }
    let claws = [1.0f32, -1.0].map(|c| {
        let d = way.normalize();
        let side = d.cross(Vec3::Y).normalize() * c;
        [
            a,
            a + d * 0.12 + side * 0.09,
            a + d * 0.22 + side * 0.15 - Vec3::Y * 0.05,
            a + d * 0.25 + side * 0.17 - Vec3::Y * 0.16,
        ]
    });
    Leg { p, pieces, claws }
}

/// How thick a claw is along its way.
#[must_use]
pub fn claw(t: f32) -> f32 {
    0.038 * (1.0 - 0.85 * t)
}

/// The load of pollen in the basket of a hind leg, about its middle: along the
/// shin, across it, and out.
#[must_use]
pub fn load(leg: &Leg, side: f32) -> (Vec3, Mat3) {
    let way = (leg.p[3] - leg.p[2]).normalize();
    let out = way.cross(vec3(0.0, 0.25, 1.0)).cross(way).normalize();
    let out = if out.z * side < 0.0 { -out } else { out };
    let up = out.cross(way);
    (
        leg.p[2].lerp(leg.p[3], 0.72) + out * 0.22,
        Mat3::from_cols(way * 0.72, up * 0.50, out * 0.44),
    )
}

/// How its lump stands out in the direction `d`.
#[must_use]
pub fn lump(d: Vec3, side: f32) -> f32 {
    1.0 + 0.10 * noise(d * 2.3 + side) + 0.05 * noise(d * 6.0)
}

/// From the head's own frame.
#[must_use]
pub fn skull(q: Vec3) -> Vec3 {
    FACE + turned() * q
}

/// The left great eye in the head's frame, `a` round and `b` from top down.
#[must_use]
pub fn ball(a: f32, b: f32) -> Vec3 {
    let n = vec3(b.sin() * a.sin(), b.cos(), b.sin() * a.cos());
    let p = n * vec3(0.60, 1.20, 0.46);
    // Taller behind, drawn in below.
    let lean = vec3(-0.10 * p.y, 0.0, -0.16 * p.y.max(0.0).powi(2));
    vec3(-0.06, 0.12, 1.36) + p + lean + vec3(0.0, 0.0, 0.10 * (-p.y).max(0.0))
}

/// The three small eyes on the crown, in the head's frame.
pub const SPARKS: [Vec3; 3] = [
    vec3(0.42, 1.32, 0.0),
    vec3(0.22, 1.48, 0.27),
    vec3(0.22, 1.48, -0.27),
];

/// Hands `put` its feelers, jaws and tongue: a line in the head's frame, the
/// thickness along it, the faces round and along it, and the side of a feeler.
pub fn mouth(mut put: impl FnMut(&[Vec3], &dyn Fn(f32) -> f32, [usize; 2], Option<f32>)) {
    for s in [1.0f32, -1.0] {
        let side = vec3(1.0, 1.0, s);
        // Scape, then ten short joints.
        let elbow = vec3(1.62, 0.34, 1.02);
        let line = [vec3(0.76, 0.12, 0.27), vec3(1.16, 0.30, 0.60), elbow];
        put(
            &line.map(|q| q * side),
            &|t| 0.066 + 0.024 * (t * PI).sin() - 0.04 * smooth(0.93, 1.0, t),
            [18, 40],
            Some(s),
        );
        let line = [
            elbow,
            vec3(1.95, 0.02, 1.13),
            vec3(2.18, -0.70, 1.24),
            vec3(2.26, -1.42, 1.28),
            vec3(2.18, -2.14, 1.24),
        ];
        put(
            &line.map(|q| q * side),
            &|t| {
                let joint = (t * 10.0).fract();
                let size = 0.055 + 0.036 * smooth(0.0, 0.25, t);
                size * (1.0 - 0.35 * (2.0 * joint - 1.0).abs().powi(8))
                    * (1.0 - smooth(0.95, 1.0, t)).max(0.05).sqrt()
            },
            [22, 260],
            Some(s),
        );
        let jaw = [
            vec3(0.16, -1.36, 0.66),
            vec3(0.32, -1.58, 0.52),
            vec3(0.42, -1.74, 0.28),
            vec3(0.44, -1.78, 0.07),
        ];
        put(
            &jaw.map(|q| q * side),
            &|t| 0.21 - 0.06 * (t * PI).sin() - 0.09 * smooth(0.8, 1.0, t),
            [20, 40],
            None,
        );
    }
    let tongue = [
        vec3(0.05, -1.45, 0.0),
        vec3(0.22, -2.10, 0.0),
        vec3(0.50, -2.80, 0.03),
        vec3(0.92, -3.55, 0.05),
    ];
    put(
        &tongue,
        &|t| 0.19 * (1.0 - t).powf(0.6) + 0.035,
        [18, 60],
        None,
    );
}

/// A plane wing: outline and veins, in millimetres from its root to its tip
/// and from its front edge back.
#[derive(Debug)]
pub struct Sail {
    pub lead: &'static [[f32; 2]],
    pub trail: &'static [[f32; 2]],
    pub veins: &'static [(f32, &'static [[f32; 2]])],
    pub long: f32,
}

pub const SAILS: [Sail; 2] = [
    Sail {
        lead: &[
            [0.0, 0.0],
            [1.0, -0.05],
            [4.0, -0.15],
            [6.5, -0.05],
            [7.6, 0.16],
            [8.3, 0.46],
            [8.75, 0.84],
            [9.0, 1.35],
        ],
        trail: &[
            [0.0, 0.30],
            [1.2, 0.75],
            [3.0, 1.70],
            [5.0, 2.62],
            [6.2, 2.92],
            [7.2, 2.88],
            [8.0, 2.56],
            [8.65, 2.02],
            [9.0, 1.35],
        ],
        veins: &[
            (
                0.052,
                &[[0.0, 0.03], [1.0, -0.01], [4.0, -0.10], [5.3, -0.08]],
            ),
            (0.050, &[[0.0, 0.13], [2.5, 0.09], [5.0, 0.03]]),
            (0.110, &[[5.15, -0.01], [5.85, 0.00]]),
            (0.034, &[[5.8, -0.05], [7.2, 0.10], [8.35, 0.50]]),
            (
                0.036,
                &[
                    [3.2, 0.10],
                    [3.45, 0.52],
                    [4.4, 0.76],
                    [5.5, 0.64],
                    [7.0, 0.55],
                    [8.0, 0.62],
                    [8.35, 0.50],
                ],
            ),
            (0.034, &[[5.35, 0.05], [5.5, 0.64]]),
            (
                0.036,
                &[
                    [2.95, 0.90],
                    [3.6, 1.05],
                    [4.9, 1.30],
                    [5.9, 1.52],
                    [6.9, 1.34],
                    [7.25, 1.22],
                ],
            ),
            (0.032, &[[3.45, 0.52], [3.6, 1.05]]),
            (0.032, &[[4.4, 0.76], [4.72, 1.27]]),
            (0.032, &[[5.6, 0.64], [5.45, 1.42]]),
            (0.032, &[[7.0, 0.55], [6.85, 1.35]]),
            (
                0.044,
                &[[0.0, 0.20], [1.4, 0.45], [2.6, 0.78], [2.95, 0.90]],
            ),
            (0.032, &[[5.0, 1.32], [4.7, 1.93]]),
            (0.030, &[[6.3, 1.46], [6.32, 1.98], [5.7, 2.20]]),
            (
                0.034,
                &[
                    [2.6, 0.78],
                    [3.1, 1.33],
                    [4.7, 1.93],
                    [5.7, 2.20],
                    [6.1, 2.42],
                ],
            ),
            (0.030, &[[3.1, 1.33], [2.9, 1.52]]),
            (0.038, &[[0.0, 0.27], [1.5, 0.75], [2.9, 1.52], [3.7, 1.98]]),
        ],
        long: 9.0,
    },
    Sail {
        lead: &[
            [0.0, 0.0],
            [2.0, -0.10],
            [3.5, -0.02],
            [5.0, 0.36],
            [5.8, 0.72],
            [6.3, 1.20],
        ],
        trail: &[
            [0.0, 0.30],
            [1.0, 0.95],
            [2.2, 1.62],
            [3.4, 1.92],
            [4.6, 1.92],
            [5.6, 1.68],
            [6.3, 1.20],
        ],
        veins: &[
            (
                0.042,
                &[[0.0, 0.05], [2.0, -0.02], [3.3, 0.06], [5.0, 0.52]],
            ),
            (0.034, &[[0.0, 0.15], [1.8, 0.45], [2.9, 0.75], [4.7, 1.14]]),
            (0.028, &[[2.7, 0.01], [2.9, 0.75]]),
            (0.032, &[[0.0, 0.25], [1.5, 0.86], [2.7, 1.38]]),
            (0.026, &[[1.8, 0.45], [1.5, 0.86]]),
        ],
        long: 6.3,
    },
];

impl Sail {
    /// How far to the nearest vein's middle, in its half widths, and in
    /// millimetres to its rim.
    #[must_use]
    pub fn vein(&self, p: Vec2) -> (f32, f32) {
        let mut best = (f32::MAX, f32::MAX);
        for (wide, line) in self.veins {
            for w in line.windows(2) {
                let (a, b) = (Vec2::from(w[0]), Vec2::from(w[1]));
                let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
                let d = p.distance(a + (b - a) * t);
                best = (best.0.min(d / wide), best.1.min(d - wide));
            }
        }
        best
    }
    #[must_use]
    pub fn height(&self, p: Vec2) -> f32 {
        let t = p.x / self.long;
        // Pleats from the root, a slight sag, crinkles between the veins.
        0.10 * (p.y * 3.4 - 0.5).sin() * smooth(0.05, 0.4, t)
            + 0.05 * noise(vec3(p.x * 0.9, p.y * 1.3, 2.0))
            + 0.014 * noise(vec3(p.x * 3.5, p.y * 5.0, 4.0))
            - 0.25 * t * t
            + 0.030 * smooth(1.6, 0.0, self.vein(p).0)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Hinge {
    pub at: Vec3,
    pub turn: Mat3,
}

/// Where its wings hang when it sits: front left, front right, hind left, hind
/// right.
#[must_use]
pub fn hinges() -> [Hinge; 4] {
    let one = |at: Vec3, way: Vec3, back: Vec3, s: f32| {
        let side = vec3(1.0, 1.0, s);
        let way = (way * side).normalize();
        let back = back * side;
        let back = (back - way * back.dot(way)).normalize();
        Hinge {
            at: at * side,
            turn: Mat3::from_cols(way, back, way.cross(back) * -s),
        }
    };
    let front = (
        vec3(0.42, 1.08, 1.80),
        vec3(-0.905, 0.085, 0.420),
        vec3(-0.30, 0.52, -0.78),
    );
    let hind = (
        vec3(-0.45, 0.86, 1.72),
        vec3(-0.93, 0.030, 0.36),
        vec3(-0.30, 0.46, -0.80),
    );
    [
        one(front.0, front.1, front.2, 1.0),
        one(front.0, front.1 + vec3(0.0, 0.05, 0.12), front.2, -1.0),
        one(hind.0, hind.1, hind.2, 1.0),
        one(hind.0, hind.1 + vec3(0.0, 0.03, 0.10), hind.2, -1.0),
    ]
}

/// A part of it that is furred.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Head,
    Chest,
    Rear,
}

/// Its hairs at one place: how many on a square millimetre, how long, half how
/// thick, which way they lie, their colour, and how many side barbs.
#[derive(Clone, Copy, Debug)]
pub struct Fur {
    pub many: f32,
    pub long: f32,
    pub half: f32,
    pub lie: Vec3,
    pub colour: Vec3,
    pub barbs: usize,
}

/// The fur at `p`; `v` is the way along its hind body.
#[must_use]
pub fn fur(part: Part, p: Vec3, v: f32) -> Option<Fur> {
    let (many, long, half, lie, colour, barbs) = match part {
        Part::Head => {
            let q = face(p);
            // Bare where the great eyes are; short on the face, a tuft on
            // the crown.
            if q.z.abs() > 1.30 && q.y > -0.95 && q.y < 1.15 {
                return None;
            }
            let crown = smooth(0.2, 0.9, q.y);
            let c = STRAW.lerp(vec3(0.27, 0.175, 0.085), crown);
            // Pale felt round the feelers, thin over the mouth.
            let shield = smooth(0.75, 0.50, q.z.abs()) * smooth(-0.15, -0.45, q.y);
            let many = 420.0 * (1.0 - 0.70 * shield) * (1.0 - 0.55 * crown);
            (many, 0.17 + 0.27 * crown, 0.0085, Vec3::Y * 0.3, c, 6)
        }
        Part::Chest => {
            // The middle of the back is worn, the sides are deep in fur.
            let worn = smooth(1.35, 0.55, vec2(p.x - 0.15, p.z).length()) * smooth(0.9, 1.5, p.y);
            let side = smooth(0.8, -0.8, p.y);
            let c = GOLD
                .lerp(STRAW, side)
                .lerp(vec3(0.24, 0.13, 0.050), 0.7 * worn);
            let many = 300.0 - 90.0 * worn;
            (many, 0.64 - 0.33 * worn, 0.0085, Vec3::NEG_X * 0.35, c, 9)
        }
        Part::Rear => {
            let (k, s) = ring(v);
            let first = k == 0;
            // Pale felt at the front of the later rings, short bristles behind.
            let felt = if (2..5).contains(&k) {
                smooth(0.42, 0.16, s)
            } else {
                0.0
            };
            let c = GOLD.lerp(STRAW, felt).lerp(GOLD * 0.7, 0.3);
            let many = if first { 120.0 } else { 48.0 + 190.0 * felt };
            let long = if first { 0.62 } else { 0.16 + 0.07 * felt };
            (
                many,
                long,
                0.0075,
                vec3(-1.6, -0.9, 0.0),
                c,
                if first { 7 } else { 3 },
            )
        }
    };
    Some(Fur {
        many,
        long,
        half,
        lie,
        colour,
        barbs,
    })
}

/// From the plan into the space of a game: ahead is +z, left +x.
fn set(p: Vec3) -> Vec3 {
    vec3(p.z, p.y, p.x)
}

const NECK: Vec3 = vec3(2.20, -0.35, 0.0);
const WAIST: Vec3 = vec3(-2.30, -0.42, 0.0);
/// Where its hind body bends, by the way from waist to sting.
const BENDS: [f32; 2] = [0.35, 0.67];
const HEAD: usize = 1;
const TAIL: usize = 2;
const WINGS: usize = 5;
const LEGS_AT: usize = 9;
const FEELERS: usize = 21;

/// Trunk, head, three of the hind body, four wings, hip and knee of six legs,
/// two feelers.
fn bones() -> Vec<Vec3> {
    let mut all = vec![Vec3::ZERO, NECK, WAIST];
    all.extend(BENDS.map(|v| 0.5 * (rear(0.0, v) + rear(0.5, v))));
    all.extend(hinges().map(|h| h.at));
    for i in 0..3 {
        for s in [1.0f32, -1.0] {
            let p = leg(i, s, Vec3::ZERO).p;
            all.extend([p[0], p[2]]);
        }
    }
    all.extend([1.0f32, -1.0].map(|s| skull(vec3(0.76, 0.12, 0.27 * s))));
    all.into_iter().map(set).collect()
}

fn lone(b: usize) -> Held {
    ([b as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

fn on_rear(v: f32) -> Held {
    let t = smooth(0.24, 0.46, v);
    let s = smooth(0.56, 0.78, v);
    let b = TAIL as u8;
    ([b, b + 1, b + 2, 0], [1.0 - t, t * (1.0 - s), t * s, 0.0])
}

/// One for a game, in metres and true to size: its body, and its clear wings
/// on the same bones. Draw both from both sides, the wings after the body.
#[must_use]
pub fn grow() -> (Body, Clear) {
    let mut c = Clay::default();
    let mut turn = 0.0f32;
    let mut chance = || {
        turn += 1.0;
        luck(turn * 0.37, 5.0)
    };
    // Hairs as single slim blades.
    let mut hairs: Vec<([Vec3; 3], Vec3, [Vec3; 2], Held)> = Vec::new();
    let mut coat = |part: Part, t: [Vec3; 3], n: Vec3, v: f32, held: Held| {
        let Some(f) = fur(part, t[0], v) else {
            return;
        };
        let area = (t[1] - t[0]).cross(t[2] - t[0]).length() * 0.5;
        // Fewer than there are, and stouter.
        for _ in 0..(area * f.many * 0.42 + chance()) as usize {
            let k = [chance(), chance(), chance()];
            let sum: f32 = k.iter().sum();
            let root = (0..3).map(|j| t[j] * (k[j] / sum)).sum::<Vec3>();
            let long = f.long * (0.60 + 0.75 * chance());
            let stray = vec3(chance(), chance(), chance()) - 0.5;
            let way = (n * 0.85 + f.lie + flow(root * 2.6) * 0.45 + stray * 0.55).normalize();
            let side = way.cross(stray).normalize_or(Vec3::Z) * f.half * 1.9;
            let shade = 0.7 + 0.6 * chance();
            hairs.push((
                [root - side, root + side, root + way * long],
                n,
                [f.colour * 0.62 * shade, f.colour * 1.15 * shade],
                held,
            ));
        }
    };
    for (part, bone, far, low, high, cell) in [
        (
            Part::Head,
            HEAD,
            head as fn(Vec3) -> f32,
            vec3(1.3, -3.4, -2.1),
            vec3(4.4, 1.5, 2.1),
            0.088,
        ),
        (
            Part::Chest,
            0,
            chest,
            vec3(-3.0, -2.3, -2.3),
            vec3(3.0, 2.3, 2.3),
            0.14,
        ),
    ] {
        let skin = nets(low, high, cell, &far);
        let first = c.body.vertices.len() as u32;
        for (&p, &n) in skin.p.iter().zip(&skin.n) {
            let colour = if part == Part::Head {
                PITCH.lerp(RUST, 0.8 * smooth(-1.15, -1.45, face(p).y))
            } else {
                let cap = smooth(0.36, 0.20, (both(p) - vec3(0.55, 0.94, 1.78)).length());
                PITCH.lerp(RUST * 0.6, cap)
            };
            let (bones, weights) = lone(bone);
            c.body.vertices.push(Vertex {
                pos: set(p),
                normal: set(n),
                colour,
                rough: 0.30,
                hair: 0.0,
                grain: Vec3::NEG_Z,
                loose: 0.0,
                bones,
                weights,
            });
        }
        for t in &skin.tris {
            c.body.indices.extend(t.map(|i| first + i as u32));
            coat(part, t.map(|i| skin.p[i]), skin.n[t[0]], 0.0, lone(bone));
        }
    }
    // The hind body, with more rows where a ring ends.
    let (nu, nv) = (44usize, 90usize);
    let spot = |k: usize| {
        (
            (k % (nu + 1)) as f32 / nu as f32,
            (k / (nu + 1)) as f32 / nv as f32,
        )
    };
    let grid: Vec<(Vec3, Vec3)> = (0..(nu + 1) * (nv + 1))
        .map(|k| {
            let (u, v) = spot(k);
            (set(rear(u, v)), banded(u, v))
        })
        .collect();
    let out = |k: usize| {
        let (u, v) = spot(k);
        let v = v.min(0.995);
        set(rear(u, v) - rear(u + 0.5, v)).normalize_or(Vec3::Y)
    };
    c.sheet(nu, nv, &grid, out, [0.27, 0.0], |k| on_rear(spot(k).1));
    for j in 0..nv {
        for i in 0..nu {
            let k = j * (nu + 1) + i;
            for t in [[k, k + 1, k + nu + 1], [k + 1, k + nu + 2, k + nu + 1]] {
                let v = spot(k).1;
                coat(
                    Part::Rear,
                    t.map(|k| set(grid[k].0)),
                    set(out(k)),
                    v,
                    on_rear(v),
                );
            }
        }
    }
    let tube = |c: &mut Clay,
                way: &[Vec3],
                size: &dyn Fn(f32) -> f32,
                rows: usize,
                colour: Vec3,
                bone: usize| {
        let first = c.body.vertices.len();
        let way: Vec<Vec3> = (0..=rows)
            .map(|i| set(bow(way, i as f32 / rows as f32)))
            .collect();
        c.tube(&way, size, colour);
        for v in &mut c.body.vertices[first..] {
            v.rough = 0.26;
            (v.bones, v.weights) = lone(bone);
        }
    };
    for i in 0..3 {
        for (j, s) in [1.0f32, -1.0].into_iter().enumerate() {
            let leg = leg(i, s, Vec3::ZERO);
            let hip = LEGS_AT + 2 * (2 * i + j);
            for (n, f) in leg.pieces.iter().enumerate() {
                let bone = hip + usize::from(n > 1);
                let (nu, nv) = (10usize, if n < 4 { 10 } else { 5 });
                let spot = |k: usize| {
                    let v = (k / (nu + 1)) as f32 / nv as f32;
                    // Closer at both ends, which are round.
                    (
                        (k % (nu + 1)) as f32 / nu as f32,
                        0.5 - 0.5 * (v * PI).cos(),
                    )
                };
                let grid: Vec<(Vec3, Vec3)> = (0..(nu + 1) * (nv + 1))
                    .map(|k| {
                        let (u, v) = spot(k);
                        (set(f.at(u, v)), f.dye(v).0)
                    })
                    .collect();
                let out = |k: usize| (grid[k].0 - set(f.dye(spot(k).1).1)).normalize_or(Vec3::Y);
                c.sheet(nu, nv, &grid, out, [0.26, 0.0], |_| lone(bone));
                // Its bristles; long ones along the edges of the basket.
                let wide = i == 2 && (n == 2 || n == 3);
                for b in 0..if wide {
                    170
                } else if n < 4 {
                    46
                } else {
                    6
                } {
                    let at = |a: f32| luck(b as f32 + 60.0 * n as f32, a + i as f32);
                    let u = if wide && b % 4 > 0 {
                        0.5 * f32::from(u8::from(b % 2 == 0)) + 0.06 * (at(1.0) - 0.5)
                    } else {
                        at(1.0)
                    };
                    let v = 0.06 + 0.88 * at(2.0);
                    let root = f.at(u, v);
                    let n = (root - f.dye(v).1).normalize_or(Vec3::Y);
                    let run = (f.ends[1] - f.ends[0]).normalize();
                    let long = if wide && b % 4 > 0 { 0.62 } else { 0.26 };
                    let stray = vec3(at(3.0), at(4.0), at(5.0)) - 0.5;
                    let way = (n * 0.75 + run * 0.8 + stray * 0.4).normalize();
                    let side = way.cross(stray).normalize_or(Vec3::Z) * 0.013;
                    let tip = root + way * long * (0.6 + 0.7 * at(6.0));
                    hairs.push((
                        [root - side, root + side, tip],
                        n,
                        [GOLD * 0.55, STRAW * 0.8],
                        lone(bone),
                    ));
                }
            }
            for way in &leg.claws {
                tube(&mut c, way, &claw, 5, RUST, hip + 1);
            }
            if i == 2 {
                let (at, turn) = load(&leg, s);
                let (nu, nv) = (26usize, 18usize);
                let grid: Vec<(Vec3, Vec3)> = (0..(nu + 1) * (nv + 1))
                    .map(|k| {
                        let (a, b) = (
                            (k % (nu + 1)) as f32 / nu as f32 * TAU,
                            (k / (nu + 1)) as f32 / nv as f32 * PI,
                        );
                        let d = vec3(a.cos() * b.sin(), b.cos(), a.sin() * b.sin());
                        let grain = noise(d * 9.0) + 0.6 * noise(d * 17.0);
                        let p = at + turn * d * (lump(d, s) + 0.035 * grain);
                        (set(p), vec3(0.68, 0.285, 0.020) * (0.92 + 0.30 * grain))
                    })
                    .collect();
                let out = |k: usize| (grid[k].0 - set(at)).normalize_or(Vec3::Y);
                c.sheet(nu, nv, &grid, out, [0.75, 0.0], |_| lone(hip + 1));
            }
        }
    }
    for s in [1.0f32, -1.0] {
        let side = vec3(1.0, 1.0, s);
        let grid: Vec<(Vec3, Vec3)> = (0..29 * 29)
            .map(|k| {
                let (u, v) = ((k % 29) as f32 / 28.0, (k / 29) as f32 / 28.0);
                let q = ball((u - 0.5) * PI * 1.15, 0.02 + v * (PI - 0.04));
                (set(skull(q * side)), vec3(0.0085, 0.0050, 0.0045))
            })
            .collect();
        let mid = set(skull(vec3(-0.06, 0.12, 0.9) * side));
        let out = |k: usize| (grid[k].0 - mid).normalize_or(Vec3::Y);
        c.sheet(28, 28, &grid, out, [0.14, 0.0], |_| lone(HEAD));
    }
    mouth(|line, size, [_, rows], feeler| {
        let line: Vec<Vec3> = line.iter().map(|&q| skull(q)).collect();
        let bone = feeler.map_or(HEAD, |s| FEELERS + usize::from(s < 0.0));
        let colour = if rows == 60 { TONGUE } else { PITCH * 1.3 };
        let rows = if rows > 200 { 60 } else { 12 };
        tube(&mut c, &line, size, rows, colour, bone);
    });
    for q in SPARKS {
        let mid = set(skull(q));
        let grid: Vec<(Vec3, Vec3)> = (0..11 * 8)
            .map(|k| {
                let (a, b) = ((k % 11) as f32 * TAU / 10.0, (k / 11) as f32 * PI / 7.0);
                let n = vec3(b.sin() * a.cos(), b.cos(), b.sin() * a.sin());
                (mid + n * 0.125, PITCH * 0.6)
            })
            .collect();
        let out = |k: usize| (grid[k].0 - mid).normalize_or(Vec3::Y);
        c.sheet(10, 7, &grid, out, [0.05, 0.0], |_| lone(HEAD));
    }
    for (p, n, [low, high], (bones, weights)) in hairs {
        let first = c.body.vertices.len() as u32;
        for (k, p) in p.into_iter().enumerate() {
            c.body.vertices.push(Vertex {
                pos: set(p),
                // Lit like the coat it is part of.
                normal: set(n),
                colour: if k == 2 { high } else { low },
                rough: 0.6,
                hair: 0.0,
                grain: Vec3::NEG_Z,
                loose: 0.0,
                bones,
                weights,
            });
        }
        c.body.indices.extend([first, first + 1, first + 2]);
    }
    (c.done(&bones()), sails())
}

/// The four wings: a clear skin, and on it the veins.
fn sails() -> Clear {
    let mut c = Clay::default();
    let mut stop = Vec::new();
    for (i, h) in hinges().iter().enumerate() {
        let sail = &SAILS[i / 2];
        let put = |p: Vec2, up: f32| set(h.at + h.turn * vec3(p.x, p.y, sail.height(p) + up));
        let out = set(h.turn.z_axis);
        let held = |_: usize| lone(WINGS + i);
        let (nu, nv) = (72usize, 26usize);
        let grid: Vec<(Vec3, Vec3)> = (0..(nu + 1) * (nv + 1))
            .map(|k| {
                let (u, v) = (
                    (k % (nu + 1)) as f32 / nu as f32,
                    (k / (nu + 1)) as f32 / nv as f32,
                );
                let p = trail(sail.lead, u).lerp(trail(sail.trail, u), v);
                (put(p, 0.0), vec3(0.34, 0.26, 0.17))
            })
            .collect();
        c.sheet(nu, nv, &grid, |_| out, [0.16, -1.0], held);
        stop.resize(c.body.vertices.len(), 0.17);
        let mut vein = |line: &dyn Fn(f32) -> Vec2, n: usize, wide: f32| {
            let grid: Vec<(Vec3, Vec3)> = (0..2 * (n + 1))
                .map(|k| {
                    let t = (k / 2) as f32 / n as f32;
                    let run = line((t + 0.02).min(1.0)) - line((t - 0.02).max(0.0));
                    let side = run.perp().normalize_or(Vec2::Y) * wide * ((k % 2) as f32 - 0.5);
                    (put(line(t) + side, 0.012), vec3(0.060, 0.022, 0.009))
                })
                .collect();
            c.sheet(1, n, &grid, |_| out, [0.3, -1.0], held);
            stop.resize(c.body.vertices.len(), 0.94);
        };
        for (wide, line) in sail.veins {
            let n = line.len() - 1;
            let at = |t: f32| {
                let x = (t * n as f32).clamp(0.0, n as f32 - 0.001);
                let (a, b) = (
                    Vec2::from(line[x as usize]),
                    Vec2::from(line[x as usize + 1]),
                );
                a.lerp(b, x.fract())
            };
            vein(&at, 4 * n, 2.0 * wide);
        }
        vein(&|t| trail(sail.lead, t), 40, 0.09);
        vein(&|t| trail(sail.trail, t), 40, 0.035);
    }
    Clear {
        body: c.done(&bones()),
        stop,
    }
}

/// One that flies from flower to flower: straight and quick, a slow look
/// before it lands, and at work once it sits.
#[derive(Clone, Debug)]
pub struct Buzz {
    /// The middle of its chest.
    pub at: Vec3,
    /// Which way it looks: 0 is along +z, and it grows to its left.
    pub yaw: f32,
    pub going: Vec3,
    /// 1 while it sits.
    pub sits: f32,
    phase: f32,
    bank: f32,
    nose: f32,
    time: f32,
    rest: Vec<Vec3>,
}

/// Beats a second (Altshuler and others, 2005, measured 230).
pub const RATE: f32 = 230.0;
/// How high its chest is above what it stands on, in metres.
pub const STANDS: f32 = 0.0037;

impl Buzz {
    #[must_use]
    pub fn new(at: Vec3, yaw: f32, time: f32) -> Self {
        Self {
            at,
            yaw,
            going: Vec3::ZERO,
            sits: 0.0,
            phase: (time * 7.3).fract(),
            bank: 0.0,
            nose: 0.0,
            time,
            rest: bones().into_iter().map(|p| p * 0.001).collect(),
        }
    }

    /// On by `dt` seconds towards `place`, to stand there or to hang before it.
    pub fn step(&mut self, dt: f32, place: Vec3, sit: bool) {
        self.time += dt;
        let t = self.time;
        let place = place + Vec3::Y * STANDS * f32::from(u8::from(sit));
        let off = place - self.at;
        let far = off.length();
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        if sit && far < 0.0015 && self.going.length() < 0.12 {
            self.at = place;
            self.going = Vec3::ZERO;
            self.sits = (self.sits + 3.5 * dt).min(1.0);
            self.bank -= self.bank * soft(8.0);
            self.nose -= self.nose * soft(8.0);
            return;
        }
        self.sits = (self.sits - 6.0 * dt).max(0.0);
        let sway = vec3(
            (t * 3.1).sin() + 0.6 * (t * 7.3 + 1.0).sin(),
            0.8 * (t * 4.3 + 2.0).sin(),
            (t * 2.7 + 4.0).sin() + 0.6 * (t * 6.7).sin(),
        ) * 0.10
            * smooth(0.02, 0.15, far);
        // From above, and slowly at the end.
        let flat = off.with_y(0.0).length();
        let above = Vec3::Y * 0.05 * smooth(0.004, 0.06, flat) * f32::from(u8::from(sit));
        let to = off + above;
        let quick = 3.4 * (1.0 - (-to.length() * 1.6).exp());
        let want = to.normalize_or_zero() * quick + sway;
        let push = (want - self.going).clamp_length_max(14.0 * dt);
        self.going += push;
        self.at += self.going * dt;
        self.phase = (self.phase + dt * RATE).fract();
        // It looks at the flower, and where it goes on the way.
        let look = if far > 0.012 {
            off.with_y(0.0)
        } else {
            Vec3::ZERO
        };
        if look.length() > 0.004 {
            let miss = (look.x.atan2(look.z) - self.yaw + PI).rem_euclid(TAU) - PI;
            let turn = (miss * 6.0).clamp(-9.0, 9.0);
            self.yaw += turn * dt;
            let lean = (-0.10 * turn * self.going.length()).clamp(-0.7, 0.7);
            self.bank += (lean - self.bank) * soft(8.0);
        } else {
            self.bank -= self.bank * soft(8.0);
        }
        let ahead = vec3(self.yaw.sin(), 0.0, self.yaw.cos()).dot(self.going);
        // It hangs tail down, and lies flatter the faster it goes.
        let nose = 0.42 - 0.13 * ahead.clamp(0.0, 3.4);
        self.nose += (nose - self.nose) * soft(7.0);
    }

    /// How wing `k` lies in the air, in the frame of the chest: its way out and
    /// the way from its front edge back.
    fn stroke(&self, k: usize) -> [Vec3; 2] {
        let s = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        // A short, quick stroke of some ninety degrees, back and forth.
        let turn = self.phase * TAU;
        let sweep = 0.78 * turn.cos() + 0.06;
        // The hind wing is hooked to the front one and trails it a little.
        let sweep = sweep - 0.20 * (k / 2) as f32;
        let up = 0.16 + 0.10 * (2.0 * turn).cos();
        let way = vec3(s * sweep.cos(), up, sweep.sin()).normalize();
        let on = vec3(-s * sweep.sin(), 0.0, sweep.cos());
        // Its front edge stays up and leads both ways; it turns over at each end.
        let fast = -turn.sin();
        let back = -on * fast * 0.80 - Vec3::Y * 0.62;
        [way, (back - way * back.dot(way)).normalize()]
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let t = self.time;
        let sits = self.sits * self.sits * (3.0 - 2.0 * self.sits);
        let trunk = Quat::from_rotation_y(self.yaw)
            * Quat::from_rotation_z(self.bank)
            * Quat::from_rotation_x(-self.nose * (1.0 - sits));
        let rest = &self.rest;
        let mut joints = vec![(trunk, self.at)];
        let hang = |joints: &[(Quat, Vec3)], from: usize, bone: usize, turn: Quat| {
            let (up, start): (Quat, Vec3) = joints[from];
            (
                (up * turn).normalize(),
                start + up * (rest[bone] - rest[from]),
            )
        };
        // The head stays level, and works at the flower.
        let nod = 0.5 * self.nose * (1.0 - sits) + 0.10 * sits * (t * 2.3).sin();
        let shake = 0.10 * sits * (t * 1.1).sin();
        joints.push(hang(
            &joints,
            0,
            HEAD,
            Quat::from_rotation_x(nod) * Quat::from_rotation_y(shake),
        ));
        // Its hind body hangs in flight and pumps air when it sits.
        let pump = 0.035 * sits * (t * 9.0).sin();
        for k in 0..3 {
            let from = if k == 0 { 0 } else { TAIL + k - 1 };
            let bend = -0.06 * (1.0 - sits) + pump;
            joints.push(hang(&joints, from, TAIL + k, Quat::from_rotation_x(bend)));
        }
        let frame =
            |[way, back]: [Vec3; 2]| Quat::from_mat3(&Mat3::from_cols(way, back, way.cross(back)));
        for (k, h) in hinges().iter().enumerate() {
            let shut = [set(h.turn.x_axis), set(h.turn.y_axis)];
            let turn = frame(self.stroke(k)) * frame(shut).inverse();
            let turn = turn.slerp(Quat::IDENTITY, sits);
            joints.push(hang(&joints, 0, WINGS + k, turn));
        }
        for i in 0..3 {
            for (j, s) in [1.0f32, -1.0].into_iter().enumerate() {
                let hip = LEGS_AT + 2 * (2 * i + j);
                let own = (t * 1.9 + 1.3 * (i + 3 * j) as f32).sin();
                // Folded under it in flight, the hind pair trailing its load.
                let (fold, lift, knee) =
                    [(0.42, 0.10, 0.95), (0.55, 0.30, 0.75), (0.30, 0.10, 0.30)][i];
                let fly =
                    Quat::from_rotation_z(-s * fold) * Quat::from_rotation_x(lift + 0.05 * own);
                let bend = Quat::from_rotation_x(if i == 0 { knee } else { 0.5 * knee })
                    * Quat::from_rotation_z(-s * knee * 0.6);
                let stand = Quat::from_rotation_x(0.05 * own);
                joints.push(hang(&joints, 0, hip, fly.slerp(stand, sits)));
                joints.push(hang(
                    &joints,
                    hip,
                    hip + 1,
                    bend.slerp(Quat::IDENTITY, sits),
                ));
            }
        }
        for (j, s) in [1.0f32, -1.0].into_iter().enumerate() {
            let feel = (t * 3.7 + 2.0 * j as f32).sin() + 0.5 * (t * 8.9 + j as f32).sin();
            let turn = Quat::from_rotation_x(0.13 * feel) * Quat::from_rotation_y(s * 0.10 * feel);
            joints.push(hang(&joints, HEAD, FEELERS + j, turn));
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
    fn it_flies_to_a_flower_and_stands_on_it() {
        let mut one = Buzz::new(vec3(3.0, 1.0, -2.0), 0.0, 1.0);
        for place in [
            vec3(0.0, 0.5, 0.0),
            vec3(0.4, 0.6, 0.2),
            vec3(4.0, 0.2, 5.0),
        ] {
            for _ in 0..60 * 12 {
                let was = one.at;
                one.step(1.0 / 60.0, place, true);
                assert!(one.at.distance(was) < 0.07, "it jumped");
                assert!(
                    one.pose()
                        .joints
                        .iter()
                        .all(|(q, p)| q.is_finite() && p.is_finite())
                );
            }
            assert!(one.sits >= 1.0, "{} m off", one.at.distance(place));
            assert!((one.at - place).distance(Vec3::Y * STANDS) < 1e-6);
        }
    }

    #[test]
    fn its_body_is_whole() {
        let (body, wings) = grow();
        let pose = Buzz::new(Vec3::ZERO, 0.0, 0.0).pose();
        crate::swim::look_over(&body, &pose, 0.0148);
        assert_eq!(wings.stop.len(), wings.body.vertices.len());
        // Spread, its wings reach about 19 mm across.
        let xs = wings.body.posed(&pose);
        let wide = xs.iter().fold(0.0f32, |m, p| m.max(p.0.x.abs())) * 2.0;
        assert!((0.012..0.024).contains(&wide), "{wide}");
    }
}
