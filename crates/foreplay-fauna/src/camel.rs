//! The dromedary: a tall, narrow frame on long legs, a neck that sweeps down
//! and up again, broad soft feet, and a hump that is all fat.
//!
//! Its outline is measured on photographs in the public domain (iNaturalist
//! observations 65803331 and 49054480, CC0); the lengths of its bones are those
//! of grown dromedaries: shoulder blade 47 cm, humerus 38, forearm 48, front
//! cannon 38, thigh 50, shank 43, hind cannon 39, skull 48.

use crate::coat::Skin;
use crate::muscle::surface;
use crate::plan::{Flesh, Gait, Limb, Lock, Plan, bone, dice};
use crate::wild_coat::Wild;
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

/// A point of a limb or a neck: x, y, z, radius, and how wide it is for its
/// depth.
type Knot = [f32; 5];

/// From the elbow to the fetlock; the knee is knot 5.
const FORELEG: [Knot; 11] = [
    [0.165, 1.080, 0.345, 0.100, 0.66],
    [0.160, 0.970, 0.375, 0.080, 0.74],
    [0.154, 0.850, 0.392, 0.066, 0.78],
    [0.150, 0.720, 0.404, 0.052, 0.86],
    [0.149, 0.635, 0.412, 0.054, 0.92],
    [0.149, 0.570, 0.416, 0.062, 0.92],
    [0.149, 0.500, 0.410, 0.050, 0.90],
    [0.149, 0.410, 0.404, 0.037, 0.88],
    [0.149, 0.290, 0.402, 0.035, 0.94],
    [0.149, 0.205, 0.402, 0.039, 1.06],
    [0.149, 0.150, 0.412, 0.041, 1.20],
];

/// From the stifle to the fetlock; the hock is knot 5.
const HINDLEG: [Knot; 11] = [
    [0.170, 1.060, -0.415, 0.112, 0.62],
    [0.164, 0.950, -0.480, 0.092, 0.64],
    [0.156, 0.830, -0.560, 0.062, 0.70],
    [0.149, 0.730, -0.632, 0.050, 0.76],
    [0.145, 0.660, -0.682, 0.050, 0.78],
    [0.143, 0.590, -0.704, 0.054, 0.78],
    [0.142, 0.510, -0.700, 0.043, 0.82],
    [0.141, 0.410, -0.690, 0.034, 0.90],
    [0.140, 0.290, -0.680, 0.033, 0.94],
    [0.140, 0.205, -0.672, 0.040, 1.06],
    [0.140, 0.150, -0.662, 0.044, 1.16],
];

/// Short pieces of a smooth curve through knots, each with where it starts.
fn curve(knots: &[Knot]) -> impl Iterator<Item = (Knot, Knot, f32)> + '_ {
    const PIECES: usize = 4;
    let last = knots.len() - 1;
    let at = move |i: usize| -> Knot {
        let (k, t) = (i / PIECES, (i % PIECES) as f32 / PIECES as f32);
        let p = |j: usize| knots[j.min(last)];
        let (a, b, c, d) = (p(k.max(1) - 1), p(k), p(k + 1), p(k + 2));
        std::array::from_fn(|n| {
            let (a, b, c, d) = (a[n], b[n], c[n], d[n]);
            b + 0.5
                * t
                * (c - a + t * (2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a)))
        })
    };
    (0..last * PIECES).map(move |i| (at(i), at(i + 1), i as f32 / PIECES as f32))
}

/// Flesh as it is laid on, bone by bone.
struct Sculptor(Vec<Flesh>);

impl Sculptor {
    fn put(&mut self, bone: usize, a: Vec3, b: Vec3, [ra, rb]: [f32; 2], wide: f32, soft: f32) {
        self.0.push(Flesh {
            bone,
            a,
            b,
            ra,
            rb,
            wide,
            soft,
            flush: false,
        });
    }
    /// A run of knots down the middle, each stretch on its bone.
    fn along(&mut self, knots: &[Knot], soft: f32, on: impl Fn(f32) -> usize) {
        for (a, b, t) in curve(knots) {
            let p = |k: Knot| vec3(k[0], k[1], k[2]);
            let soft = if t == 0.0 { soft } else { 0.012 };
            self.put(on(t), p(a), p(b), [a[3], b[3]], a[4], soft);
        }
    }
}

impl Plan {
    /// A lean racing dromedary: two metres at the hump, 1.8 at the withers.
    pub fn camel(seed: u64) -> Self {
        use bone::*;
        let front = Limb {
            blade: Some(vec3(0.075, 1.740, 0.400)),
            joints: [
                vec3(0.150, 1.310, 0.590),
                vec3(0.165, 1.050, 0.320),
                vec3(0.149, 0.570, 0.412),
                vec3(0.149, 0.175, 0.402),
                vec3(0.149, 0.0, 0.470),
            ],
        };
        let hind = Limb {
            blade: None,
            joints: [
                vec3(0.120, 1.500, -0.640),
                vec3(0.172, 1.040, -0.440),
                vec3(0.143, 0.590, -0.712),
                vec3(0.140, 0.175, -0.672),
                vec3(0.140, 0.0, -0.600),
            ],
        };
        let (neck, nape) = (vec3(0.0, 1.500, 0.660), vec3(0.0, 1.420, 1.170));
        let (poll, nose) = (vec3(0.0, 2.120, 1.530), vec3(0.0, 2.060, 1.980));
        let (bones, legs) = Self::frame(
            [
                vec3(0.0, 1.600, -0.380),
                vec3(0.0, 1.600, 0.100),
                neck,
                nape,
                poll,
                nose,
            ],
            vec3(0.0, 1.485, -0.815),
            [vec3(0.074, 2.178, 1.515), vec3(0.124, 2.232, 1.502)],
            [vec3(0.0, 1.480, -0.850), vec3(0.0, 1.080, -0.945)],
            &front,
            &hind,
        );
        let mut s = Sculptor(Vec::new());
        let stout = 0.96 + 0.08 * dice(seed, 1);
        let mid = |y: f32, z: f32| vec3(0.0, y, z);

        // The barrel: deep and narrow at the elbows, round behind, drawn up at
        // the flank.
        for (bone, a, b, r, wide, soft) in [
            (
                CHEST,
                mid(1.330, 0.500),
                mid(1.350, 0.300),
                [0.290, 0.345],
                0.60,
                0.10,
            ),
            (
                CHEST,
                mid(1.350, 0.300),
                mid(1.375, 0.080),
                [0.345, 0.335],
                0.72,
                0.10,
            ),
            (
                LOIN,
                mid(1.375, 0.080),
                mid(1.400, -0.160),
                [0.335, 0.310],
                0.88,
                0.10,
            ),
            (
                LOIN,
                mid(1.400, -0.160),
                mid(1.450, -0.390),
                [0.310, 0.235],
                0.92,
                0.08,
            ),
            (
                PELVIS,
                mid(1.450, -0.390),
                mid(1.480, -0.620),
                [0.230, 0.185],
                0.98,
                0.08,
            ),
            (
                PELVIS,
                mid(1.475, -0.600),
                mid(1.390, -0.790),
                [0.180, 0.105],
                1.05,
                0.10,
            ),
        ] {
            s.put(bone, a, b, r, wide * stout, soft);
        }
        // Withers, back, loin and croup along the top.
        for (bone, a, b, r, wide, soft) in [
            (
                CHEST,
                mid(1.620, 0.590),
                mid(1.690, 0.430),
                [0.115, 0.115],
                0.80,
                0.12,
            ),
            (
                CHEST,
                mid(1.690, 0.430),
                mid(1.660, 0.180),
                [0.115, 0.130],
                0.85,
                0.10,
            ),
            (
                LOIN,
                mid(1.660, 0.180),
                mid(1.620, -0.180),
                [0.130, 0.120],
                1.05,
                0.08,
            ),
            (
                LOIN,
                mid(1.620, -0.180),
                mid(1.580, -0.420),
                [0.115, 0.110],
                1.10,
                0.08,
            ),
            (
                PELVIS,
                mid(1.580, -0.420),
                mid(1.525, -0.640),
                [0.110, 0.115],
                1.25,
                0.08,
            ),
            (
                PELVIS,
                mid(1.525, -0.640),
                mid(1.420, -0.820),
                [0.100, 0.062],
                1.30,
                0.08,
            ),
        ] {
            s.put(bone, a, b, r, wide, soft);
        }
        // The hump, steeper behind than in front.
        s.put(
            LOIN,
            mid(1.660, 0.090),
            mid(1.885, 0.020),
            [0.195, 0.056],
            0.70,
            0.16,
        );
        s.put(
            LOIN,
            mid(1.640, 0.220),
            mid(1.780, 0.090),
            [0.130, 0.080],
            0.74,
            0.14,
        );
        s.put(
            LOIN,
            mid(1.620, -0.100),
            mid(1.790, -0.020),
            [0.140, 0.075],
            0.74,
            0.12,
        );
        // The breastbone, and the pad it kneels on.
        s.put(
            CHEST,
            mid(1.180, 0.620),
            mid(1.080, 0.380),
            [0.098, 0.100],
            0.95,
            0.12,
        );
        s.put(
            CHEST,
            mid(1.010, 0.300),
            mid(1.015, 0.200),
            [0.058, 0.050],
            1.45,
            0.045,
        );

        // The neck hangs from the withers like a swan's.
        s.along(
            &[
                [0.0, 1.430, 0.480, 0.245, 0.56],
                [0.0, 1.400, 0.660, 0.205, 0.56],
                [0.0, 1.360, 0.860, 0.170, 0.58],
                [0.0, 1.355, 1.040, 0.152, 0.58],
                [0.0, 1.430, 1.200, 0.142, 0.58],
                [0.0, 1.580, 1.320, 0.130, 0.60],
                [0.0, 1.760, 1.400, 0.116, 0.64],
                [0.0, 1.930, 1.460, 0.106, 0.70],
                [0.0, 2.060, 1.525, 0.100, 0.78],
            ],
            0.14,
            |t| match t {
                t if t < 1.0 => CHEST,
                t if t < 3.6 => NECK,
                _ => NAPE,
            },
        );
        // The cord along its back, and the windpipe and gullet in front.
        s.put(
            NECK,
            mid(1.590, 0.560),
            mid(1.490, 0.860),
            [0.060, 0.034],
            0.70,
            0.10,
        );
        s.put(
            NECK,
            mid(1.490, 0.860),
            mid(1.500, 1.030),
            [0.034, 0.030],
            0.70,
            0.05,
        );

        // The head, from the poll: across, down the face, and out of it.
        let down = (nose - poll).normalize();
        let brow = vec3(0.0, down.z, -down.y);
        let h = |x: f32, t: f32, u: f32| poll + Vec3::X * x + down * t + brow * u;
        for (a, b, r, wide, soft) in [
            // Braincase, forehead, the dip before the eyes and the arched nose,
            // along the outline of a photographed head.
            (
                [0.000, 0.020, 0.036],
                [0.000, 0.075, 0.042],
                [0.071, 0.072],
                1.000,
                0.030,
            ),
            (
                [0.000, 0.075, 0.042],
                [0.000, 0.165, 0.018],
                [0.072, 0.062],
                0.980,
                0.030,
            ),
            (
                [0.000, 0.165, 0.018],
                [0.000, 0.255, 0.032],
                [0.062, 0.056],
                0.860,
                0.030,
            ),
            (
                [0.000, 0.255, 0.032],
                [0.000, 0.345, 0.038],
                [0.056, 0.051],
                0.740,
                0.030,
            ),
            (
                [0.000, 0.345, 0.038],
                [0.000, 0.400, 0.012],
                [0.051, 0.046],
                0.820,
                0.030,
            ),
            (
                [0.000, 0.395, 0.004],
                [0.000, 0.424, -0.014],
                [0.044, 0.030],
                1.220,
                0.030,
            ),
            // The jaw rises in one line to the lower lip, which hangs.
            (
                [0.000, 0.050, -0.066],
                [0.000, 0.135, -0.076],
                [0.062, 0.060],
                0.920,
                0.050,
            ),
            (
                [0.000, 0.135, -0.076],
                [0.000, 0.235, -0.057],
                [0.060, 0.044],
                0.900,
                0.040,
            ),
            (
                [0.000, 0.235, -0.057],
                [0.000, 0.335, -0.046],
                [0.044, 0.030],
                0.980,
                0.040,
            ),
            (
                [0.000, 0.340, -0.058],
                [0.000, 0.412, -0.061],
                [0.022, 0.022],
                1.550,
                0.020,
            ),
        ] {
            let p = |v: [f32; 3]| h(v[0], v[1], v[2]);
            s.put(HEAD, p(a), p(b), r, wide, soft);
        }
        for side in [1.0f32, -1.0] {
            for (a, b, r, soft) in [
                // A heavy brow over the eye, and the arch behind and under it.
                (
                    [0.060, 0.144, 0.050],
                    [0.080, 0.182, 0.053],
                    [0.021, 0.023],
                    0.030,
                ),
                (
                    [0.080, 0.182, 0.053],
                    [0.066, 0.222, 0.044],
                    [0.023, 0.013],
                    0.030,
                ),
                (
                    [0.072, 0.120, 0.006],
                    [0.078, 0.168, -0.012],
                    [0.018, 0.016],
                    0.030,
                ),
                (
                    [0.078, 0.168, -0.012],
                    [0.072, 0.232, -0.008],
                    [0.016, 0.014],
                    0.030,
                ),
                (
                    [0.072, 0.232, -0.008],
                    [0.046, 0.310, -0.010],
                    [0.014, 0.010],
                    0.030,
                ),
                // The chewing muscle, and the cheek down to the mouth.
                (
                    [0.058, 0.075, -0.066],
                    [0.055, 0.165, -0.080],
                    [0.038, 0.032],
                    0.040,
                ),
                (
                    [0.055, 0.165, -0.066],
                    [0.040, 0.290, -0.040],
                    [0.028, 0.022],
                    0.040,
                ),
                // The bridge of the nose, and the wings of the nostril: two
                // lips, one over the other, that shut like a purse.
                (
                    [0.026, 0.235, 0.056],
                    [0.026, 0.325, 0.062],
                    [0.020, 0.019],
                    0.030,
                ),
                (
                    [0.028, 0.370, 0.059],
                    [0.028, 0.396, 0.055],
                    [0.012, 0.013],
                    0.016,
                ),
                (
                    [0.028, 0.396, 0.055],
                    [0.015, 0.420, 0.043],
                    [0.013, 0.010],
                    0.016,
                ),
                (
                    [0.031, 0.366, 0.034],
                    [0.030, 0.398, 0.028],
                    [0.013, 0.014],
                    0.016,
                ),
                (
                    [0.030, 0.398, 0.028],
                    [0.016, 0.424, 0.018],
                    [0.014, 0.011],
                    0.016,
                ),
                // Each half of the upper lip.
                (
                    [0.034, 0.335, -0.012],
                    [0.026, 0.424, -0.020],
                    [0.026, 0.024],
                    0.018,
                ),
                // Root of the ear.
                (
                    [0.066, 0.010, 0.050],
                    [0.075, 0.000, 0.064],
                    [0.026, 0.021],
                    0.030,
                ),
            ] {
                let p = |v: [f32; 3]| h(v[0] * side, v[1], v[2]);
                s.put(HEAD, p(a), p(b), r, 1.0, soft);
            }
        }
        s.put(
            TAIL,
            mid(1.490, -0.835),
            mid(1.180, -0.935),
            [0.034, 0.016],
            1.0,
            0.04,
        );

        for (i, leg) in legs.iter().enumerate() {
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            let v = |x: f32, y: f32, z: f32| vec3(x * side, y, z);
            if let Some(blade) = leg.blade {
                s.put(
                    blade,
                    v(0.080, 1.640, 0.420),
                    v(0.140, 1.330, 0.540),
                    [0.105, 0.102],
                    0.48,
                    0.10,
                );
                s.put(
                    blade,
                    v(0.120, 1.480, 0.340),
                    v(0.158, 1.200, 0.330),
                    [0.130, 0.125],
                    0.50,
                    0.10,
                );
                s.put(
                    leg.upper,
                    v(0.146, 1.300, 0.560),
                    v(0.160, 1.110, 0.380),
                    [0.088, 0.098],
                    0.62,
                    0.10,
                );
            } else {
                s.put(
                    leg.upper,
                    v(0.095, 1.480, -0.600),
                    v(0.155, 1.120, -0.460),
                    [0.180, 0.135],
                    0.56,
                    0.10,
                );
                s.put(
                    leg.upper,
                    v(0.095, 1.420, -0.780),
                    v(0.140, 1.060, -0.600),
                    [0.115, 0.110],
                    0.66,
                    0.12,
                );
                s.put(
                    leg.upper,
                    v(0.140, 1.200, -0.420),
                    v(0.168, 1.040, -0.410),
                    [0.112, 0.074],
                    0.60,
                    0.14,
                );
            }
            let (line, x, z) = if leg.front {
                (&FORELEG, 0.149, 0.402)
            } else {
                (&HINDLEG, 0.140, -0.672)
            };
            let line = line.map(|k| [k[0] * side, k[1], k[2], k[3], k[4]]);
            s.along(
                &line,
                0.06,
                |t| if t < 5.0 { leg.lower } else { leg.cannon },
            );
            if leg.front {
                // The bone behind the knee, the tendons, and the elbow's pad.
                s.put(
                    leg.cannon,
                    v(0.149, 0.575, 0.366),
                    v(0.149, 0.500, 0.372),
                    [0.024, 0.020],
                    0.9,
                    0.030,
                );
                s.put(
                    leg.cannon,
                    v(0.149, 0.480, 0.374),
                    v(0.149, 0.220, 0.372),
                    [0.017, 0.022],
                    0.9,
                    0.020,
                );
                s.put(
                    leg.lower,
                    v(0.158, 1.095, 0.262),
                    v(0.158, 1.040, 0.272),
                    [0.040, 0.030],
                    0.9,
                    0.040,
                );
            } else {
                // The heel, and the cord above it.
                s.put(
                    leg.lower,
                    v(0.150, 0.880, -0.610),
                    v(0.144, 0.690, -0.756),
                    [0.022, 0.020],
                    0.8,
                    0.040,
                );
                s.put(
                    leg.cannon,
                    v(0.144, 0.672, -0.758),
                    v(0.142, 0.520, -0.738),
                    [0.026, 0.022],
                    0.85,
                    0.030,
                );
                s.put(
                    leg.cannon,
                    v(0.142, 0.500, -0.728),
                    v(0.140, 0.220, -0.702),
                    [0.017, 0.021],
                    0.9,
                    0.020,
                );
            }
            // Two toes on one broad cushion, each with a nail in front.
            let grow = if leg.front { 1.0 } else { 0.90 };
            let f = |dx: f32, y: f32, dz: f32| v(x + dx * grow, y, z + dz * grow);
            for toe in [-1.0f32, 1.0] {
                s.put(
                    leg.foot,
                    f(0.018 * toe, 0.150, 0.006),
                    f(0.032 * toe, 0.082, 0.052),
                    [0.040, 0.038],
                    1.0,
                    0.012,
                );
                s.put(
                    leg.foot,
                    f(0.032 * toe, 0.082, 0.052),
                    f(0.038 * toe, 0.040, 0.104),
                    [0.038, 0.030],
                    1.0,
                    0.012,
                );
                s.put(
                    leg.foot,
                    f(0.037 * toe, 0.040, 0.108),
                    f(0.034 * toe, 0.024, 0.130),
                    [0.024, 0.014],
                    0.85,
                    0.006,
                );
            }
            let ring = |a: f32| f(0.066 * a.sin(), 0.026, 0.036 + 0.066 * a.cos());
            for k in 0..14 {
                // Open in front, between the toes.
                let a = |k: usize| 0.36 + (std::f32::consts::TAU - 0.72) * k as f32 / 14.0;
                s.put(
                    leg.foot,
                    ring(a(k)),
                    ring(a(k + 1)),
                    [0.026 * grow; 2],
                    1.0,
                    0.012,
                );
            }
            s.put(
                leg.foot,
                f(0.0, 0.046, -0.010),
                f(0.0, 0.040, 0.050),
                [0.044, 0.040],
                1.25,
                0.030,
            );
        }

        // Cut out of the finished head: the slits of the nostrils, the split
        // in the upper lip, and the mouth.
        let skull: Vec<Flesh> = s.0.iter().filter(|f| f.bone == HEAD).copied().collect();
        let mut hollows = Vec::new();
        let mut carve = |a: Vec3, b: Vec3, r: [f32; 2], soft: f32| {
            hollows.push(Flesh {
                bone: HEAD,
                a,
                b,
                ra: r[0],
                rb: r[1],
                wide: 1.0,
                soft,
                flush: false,
            });
        };
        for side in [1.0f32, -1.0] {
            // From the side of the nose round to its front, all but level.
            let rim = |turn: f32, u: f32| {
                let way = Vec3::X * side * turn.cos() + down * turn.sin();
                surface(&skull, h(0.004 * side, 0.374, u), way)
            };
            let slit = [
                rim(-0.10, 0.048),
                rim(0.22, 0.047),
                rim(0.52, 0.044),
                rim(0.80, 0.040),
                rim(1.05, 0.034),
            ];
            for (k, w) in slit.windows(2).enumerate() {
                let r = [0.0020, 0.0040, 0.0050, 0.0046, 0.0025];
                carve(w[0], w[1], [r[k], r[k + 1]], 0.004);
                let deep = |p: Vec3| p.lerp(h(0.012 * side, 0.375, 0.036), 0.45);
                carve(deep(w[0]), deep(w[1]), [r[k], r[k + 1]], 0.003);
            }
        }
        let split = |u: f32| surface(&skull, h(0.0, 0.38, u), down);
        carve(split(0.022), split(0.000), [0.0008, 0.0018], 0.005);
        carve(split(0.000), split(-0.028), [0.0014, 0.0038], 0.004);
        carve(split(-0.028), split(-0.044), [0.0038, 0.0042], 0.004);
        let middle = |a: f32| h(0.0, 0.36 - 0.02 * a.abs(), -0.043 + 0.024 * a * a);
        let line: Vec<Vec3> = (-14..=14)
            .map(|i| {
                let a = i as f32 / 14.0;
                // From the corners, high under the cheek, to the front, low.
                let from = h(
                    0.0,
                    0.388 - 0.062 * a.abs().powf(2.2),
                    -0.044 + 0.026 * a.abs().powf(2.6),
                );
                surface(
                    &skull,
                    from,
                    Vec3::X * (a * 1.5).sin() + down * (a * 1.5).cos(),
                )
            })
            .collect();
        for (k, w) in line.windows(2).enumerate() {
            let r = |k: usize| 0.0034 - 0.0022 * (k as f32 / 14.0 - 1.0).abs().powi(4);
            let inner = |p: Vec3, k: usize| p.lerp(middle(k as f32 / 14.0 - 1.0), 0.16);
            carve(w[0], w[1], [r(k), r(k + 1)], 0.004);
            carve(inner(w[0], k), inner(w[1], k + 1), [r(k), r(k + 1)], 0.003);
        }

        // The tuft of the tail.
        let own = |k: u64| dice(seed + 3, k);
        let locks = (0..90)
            .map(|i| {
                let (a, d) = (own(3000 + i) * std::f32::consts::TAU, own(3300 + i));
                let at = mid(1.360, -0.890).lerp(mid(1.120, -0.945), d.sqrt());
                Lock {
                    bone: TAIL,
                    root: at + vec3(a.cos(), 0.0, a.sin()) * 0.014,
                    way: vec3(a.cos() * 0.25, -0.8, a.sin() * 0.2 - 0.10),
                    long: 0.10 + 0.14 * own(3600 + i),
                    wide: 0.008,
                }
            })
            .collect();
        let mut plan = Self {
            name: "dromedary",
            seed,
            bones,
            flesh: s.0,
            hollows,
            legs,
            mass: 450.0,
            hip: 1.50,
            mouth: h(0.0, 0.420, -0.082),
            eyes: [h(0.080, 0.184, 0.024), h(-0.080, 0.184, 0.024)],
            eye_radius: 0.0215,
            sight: AnimalEye::Camel,
            gaze: vec3(0.88, 0.06, 0.47),
            lean: 0.55,
            ribs: 12,
            antlers: Vec::new(),
            locks,
            ear: [0.36, 2.5],
            easy: [0.02, 0.0, 0.0],
            high: [-0.06, -0.05, 0.06],
            graze: [1.30, 0.70, -1.20],
            bow: 0.6,
            flag: 0.9,
            gaits: vec![
                // Both feet of a side swing almost together.
                Gait {
                    name: "walk",
                    from: 0.0,
                    lands: [0.17, 0.67, 0.0, 0.5],
                    duty: 0.64,
                    lift: 0.06,
                    bob: [0.010, 2.0, 0.30],
                    rock: [-0.018, 2.0, 0.05],
                    arch: [0.0, 0.0],
                    sway: 0.030,
                    rush: 0.0,
                    stride: 0.95,
                    tip: 0.35,
                },
                Gait {
                    name: "pace",
                    from: 0.50,
                    lands: [0.04, 0.54, 0.0, 0.5],
                    duty: 0.37,
                    lift: 0.10,
                    bob: [0.022, 2.0, 0.23],
                    rock: [-0.012, 2.0, 0.05],
                    arch: [0.0, 0.0],
                    sway: 0.034,
                    rush: 0.10,
                    stride: 0.78,
                    tip: 0.35,
                },
                Gait {
                    name: "gallop",
                    from: 2.1,
                    lands: [0.52, 0.38, 0.12, 0.0],
                    duty: 0.25,
                    lift: 0.15,
                    bob: [0.032, 1.0, 0.36],
                    rock: [0.060, 1.0, 0.10],
                    arch: [0.05, 0.93],
                    sway: 0.0,
                    rush: 0.6,
                    stride: 0.80,
                    tip: 0.45,
                },
            ],
            skin: Skin::wild(seed, Wild::Camel),
            paws: None,
            whiskers: (h(0.0, 0.424, -0.030), 0.0),
        };
        plan.flush();
        plan.shorten();
        plan.sockets();
        plan
    }

    /// The trunk behind the shoulders, drawn together to the length it has on
    /// photographs: from breast to buttock three quarters of the height of the
    /// hump. The hind legs go along as they are.
    fn shorten(&mut self) {
        const FROM: f32 = 0.48;
        const KEEP: f32 = 0.85;
        let place = |on: usize, p: Vec3| {
            let z = if on >= bone::LEGS {
                // Each leg as one, from its hip or elbow.
                let root = if p.z < 0.0 { -0.64 } else { 0.40 };
                p.z + (FROM - root) * (1.0 - KEEP)
            } else if on == bone::TAIL {
                p.z + (FROM + 0.85) * (1.0 - KEEP)
            } else {
                p.z + (FROM - p.z).max(0.0) * (1.0 - KEEP)
            };
            vec3(p.x, p.y, z)
        };
        for f in self.flesh.iter_mut().chain(&mut self.hollows) {
            (f.a, f.b) = (place(f.bone, f.a), place(f.bone, f.b));
        }
        for (i, b) in self.bones.iter_mut().enumerate() {
            (b.head, b.tail) = (place(i, b.head), place(i, b.tail));
        }
        for l in &mut self.locks {
            l.root = place(l.bone, l.root);
        }
    }
}
