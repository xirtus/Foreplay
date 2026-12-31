//! The riding horse: about 1.55 m at the withers.

use crate::coat::Skin;
use crate::horse_coat::Paint;
use crate::muscle::surface;
use crate::plan::{Flesh, Gait, Limb, Lock, Plan, bone, dice};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

/// A leg from the elbow or stifle down: x, y, z, radius, and how wide it is
/// for its depth. The knee or hock is point 3 to 4, the fetlock point 8.
type Leg = [[f32; 5]; 11];

const FORELEG: Leg = [
    [0.154, 0.920, 0.455, 0.092, 0.80],
    [0.146, 0.775, 0.464, 0.066, 0.82],
    [0.139, 0.640, 0.474, 0.047, 0.84],
    [0.133, 0.530, 0.482, 0.043, 0.88],
    [0.131, 0.470, 0.482, 0.040, 0.88],
    [0.130, 0.400, 0.474, 0.029, 0.90],
    [0.128, 0.310, 0.470, 0.026, 0.90],
    [0.126, 0.245, 0.466, 0.030, 0.90],
    [0.125, 0.205, 0.460, 0.038, 0.90],
    [0.125, 0.150, 0.492, 0.032, 0.95],
    [0.125, 0.095, 0.522, 0.037, 0.97],
];

const HINDLEG: Leg = [
    [0.170, 0.945, -0.420, 0.112, 0.66],
    [0.158, 0.820, -0.505, 0.084, 0.68],
    [0.146, 0.715, -0.595, 0.060, 0.72],
    [0.137, 0.630, -0.668, 0.047, 0.76],
    [0.135, 0.560, -0.682, 0.043, 0.80],
    [0.134, 0.470, -0.672, 0.031, 0.86],
    [0.132, 0.350, -0.655, 0.028, 0.88],
    [0.131, 0.250, -0.644, 0.031, 0.90],
    [0.130, 0.210, -0.642, 0.038, 0.90],
    [0.130, 0.150, -0.610, 0.032, 0.95],
    [0.130, 0.095, -0.584, 0.037, 0.97],
];

/// Short pieces of a smooth curve through the points of a leg, each with
/// where along the leg it starts.
pub(crate) fn curve(leg: &[[f32; 5]]) -> impl Iterator<Item = ([f32; 5], [f32; 5], f32)> + '_ {
    const PIECES: usize = 4;
    let last = leg.len() - 1;
    let at = move |i: usize| {
        let (k, t) = (i / PIECES, (i % PIECES) as f32 / PIECES as f32);
        let p = |j: usize| leg[j.min(last)];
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

impl Plan {
    /// A riding horse. The seed picks its build and its colour: bay, chestnut,
    /// black, dapple grey or palomino, with its own socks and blaze.
    pub fn horse(seed: u64) -> Self {
        Self::horse_in(seed, Paint::pick(seed))
    }

    /// The same, in a colour you choose.
    pub fn horse_in(seed: u64, paint: Paint) -> Self {
        use bone::*;
        // From joint to joint as in three Arab horses of 1.51 m whose bones were
        // measured: humerus 31, radius 36, femur 42, tibia 38, metacarpal 25 and
        // metatarsal 30 cm over all, and the small bones of knee and hock.
        let front = Limb {
            blade: Some(vec3(0.060, 1.470, 0.400)),
            joints: [
                vec3(0.150, 1.070, 0.660),
                vec3(0.152, 0.880, 0.440),
                vec3(0.131, 0.492, 0.476),
                vec3(0.125, 0.205, 0.464),
                vec3(0.125, 0.0, 0.590),
            ],
        };
        let hind = Limb {
            blade: None,
            joints: [
                vec3(0.115, 1.240, -0.570),
                vec3(0.172, 0.888, -0.412),
                vec3(0.135, 0.587, -0.677),
                vec3(0.130, 0.210, -0.640),
                vec3(0.130, 0.0, -0.510),
            ],
        };
        let neck = vec3(0.0, 1.240, 0.560);
        let nape = vec3(0.0, 1.590, 0.880);
        let poll = vec3(0.0, 1.850, 1.080);
        let nose = vec3(0.0, 1.410, 1.440);
        let (bones, legs) = Self::frame(
            [
                vec3(0.0, 1.330, -0.284),
                vec3(0.0, 1.300, 0.078),
                neck,
                nape,
                poll,
                nose,
            ],
            vec3(0.0, 1.285, -0.640),
            [vec3(0.046, 1.862, 1.076), vec3(0.074, 2.040, 1.100)],
            [vec3(0.0, 1.280, -0.660), vec3(0.0, 1.000, -0.790)],
            &front,
            &hind,
        );

        let mut flesh = Vec::new();
        let mut put = |bone, a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32, soft: f32| {
            flesh.push(Flesh {
                bone,
                a,
                b,
                ra,
                rb,
                wide,
                soft,
                flush: false,
            });
        };
        let stout = 0.95 + 0.10 * dice(seed, 1);
        // A deep chest, a level back, a round croup.
        put(
            CHEST,
            vec3(0.0, 1.105, 0.420),
            vec3(0.0, 1.100, 0.144),
            0.300,
            0.345,
            0.77 * stout,
            0.10,
        );
        put(
            CHEST,
            vec3(0.0, 1.408, 0.375),
            vec3(0.0, 1.335, 0.095),
            0.125,
            0.112,
            0.55,
            0.10,
        );
        put(
            CHEST,
            vec3(0.0, 1.130, 0.575),
            vec3(0.0, 0.970, 0.380),
            0.160,
            0.130,
            0.95,
            0.18,
        );
        put(
            LOIN,
            vec3(0.0, 1.100, 0.144),
            vec3(0.0, 1.122, -0.200),
            0.345,
            0.315,
            0.80 * stout,
            0.03,
        );
        put(
            LOIN,
            vec3(0.0, 1.335, 0.111),
            vec3(0.0, 1.330, -0.268),
            0.115,
            0.128,
            1.05,
            0.09,
        );
        put(
            PELVIS,
            vec3(0.0, 1.160, -0.218),
            vec3(0.0, 1.180, -0.500),
            0.285,
            0.235,
            0.94,
            0.04,
        );
        put(
            PELVIS,
            vec3(0.0, 1.300, -0.330),
            vec3(0.0, 1.205, -0.570),
            0.165,
            0.130,
            1.25,
            0.11,
        );
        // The neck: deep at the shoulder, flat-sided, arched along the crest.
        put(
            CHEST,
            vec3(0.0, 1.220, 0.342),
            vec3(0.0, 1.240, 0.560),
            0.290,
            0.245,
            0.50,
            0.16,
        );
        put(
            NECK,
            vec3(0.0, 1.240, 0.560),
            vec3(0.0, 1.560, 0.880),
            0.268,
            0.174,
            0.44,
            0.06,
        );
        put(
            NAPE,
            vec3(0.0, 1.560, 0.880),
            vec3(0.0, 1.792, 1.026),
            0.174,
            0.106,
            0.50,
            0.03,
        );
        put(
            NECK,
            vec3(0.0, 1.450, 0.560),
            vec3(0.0, 1.705, 0.825),
            0.070,
            0.055,
            0.62,
            0.14,
        );
        put(
            NAPE,
            vec3(0.0, 1.705, 0.825),
            vec3(0.0, 1.840, 1.010),
            0.055,
            0.050,
            0.72,
            0.10,
        );
        // The head, measured from the poll: across, down the face, and out of it.
        // Sizes are those of real skulls: 54 cm long, 23 cm across the cheekbones
        // and 27 cm deep at the jaw, with skin and muscle on top.
        let down = (nose - poll).normalize();
        let brow = vec3(0.0, down.z, -down.y);
        let h = |x: f32, t: f32, u: f32| poll + Vec3::X * x + down * t + brow * u;
        let mut part = |a: [f32; 3], b: [f32; 3], ra: f32, rb: f32, wide: f32, soft: f32| {
            put(
                HEAD,
                h(a[0], a[1], a[2]),
                h(b[0], b[1], b[2]),
                ra,
                rb,
                wide,
                soft,
            );
        };
        // Braincase, face, cheeks, jaw, muzzle, upper lip, lower lip and chin.
        part(
            [0.0, 0.025, -0.012],
            [0.0, 0.120, -0.008],
            0.080,
            0.087,
            0.98,
            0.05,
        );
        part(
            [0.0, 0.120, -0.008],
            [0.0, 0.420, -0.002],
            0.086,
            0.047,
            0.90,
            0.04,
        );
        part(
            [0.0, 0.130, -0.082],
            [0.0, 0.290, -0.066],
            0.114,
            0.080,
            0.80,
            0.04,
        );
        part(
            [0.0, 0.290, -0.066],
            [0.0, 0.445, -0.052],
            0.078,
            0.046,
            0.86,
            0.04,
        );
        part(
            [0.0, 0.350, -0.004],
            [0.0, 0.505, -0.002],
            0.045,
            0.049,
            1.08,
            0.03,
        );
        part(
            [0.0, 0.500, -0.020],
            [0.0, 0.535, -0.019],
            0.039,
            0.037,
            1.30,
            0.03,
        );
        part(
            [0.0, 0.450, -0.060],
            [0.0, 0.522, -0.052],
            0.035,
            0.027,
            1.40,
            0.02,
        );
        part(
            [0.0, 0.452, -0.074],
            [0.0, 0.480, -0.072],
            0.026,
            0.021,
            1.35,
            0.03,
        );
        for s in [1.0f32, -1.0] {
            // The flat bridge of the nose.
            part(
                [0.024 * s, 0.140, 0.048],
                [0.021 * s, 0.440, 0.028],
                0.028,
                0.019,
                1.0,
                0.03,
            );
            // The brow over the eye, the arch behind it, the crest of the cheek.
            part(
                [0.076 * s, 0.140, 0.044],
                [0.085 * s, 0.186, 0.047],
                0.019,
                0.014,
                1.0,
                0.04,
            );
            part(
                [0.092 * s, 0.150, 0.004],
                [0.080 * s, 0.070, -0.004],
                0.019,
                0.018,
                1.0,
                0.04,
            );
            part(
                [0.088 * s, 0.200, -0.014],
                [0.067 * s, 0.318, -0.027],
                0.018,
                0.010,
                1.0,
                0.025,
            );
            // The muscle that lifts the upper lip, from under the eye to the
            // nostril, and the two bellies of the cheek muscle behind the
            // corner of the mouth.
            for (a, b, ra, rb) in [
                // The chewing muscle again: its round front edge.
                ([0.082, 0.150, -0.055], [0.076, 0.232, -0.085], 0.026, 0.020),
                ([0.060, 0.250, 0.020], [0.049, 0.335, 0.022], 0.007, 0.013),
                ([0.049, 0.335, 0.022], [0.036, 0.445, 0.030], 0.013, 0.007),
                ([0.057, 0.300, -0.038], [0.046, 0.440, -0.030], 0.016, 0.012),
                ([0.054, 0.300, -0.068], [0.040, 0.430, -0.056], 0.015, 0.012),
            ] {
                let side = |p: [f32; 3]| [p[0] * s, p[1], p[2]];
                part(side(a), side(b), ra, rb, 1.0, 0.032);
            }
            // The flat disc of the great chewing muscle.
            part(
                [0.064 * s, 0.150, -0.100],
                [0.060 * s, 0.225, -0.118],
                0.046,
                0.044,
                0.9,
                0.04,
            );
            // Its round edge, over the angle of
            // the jaw: measured on plate 6 of Ellenberger, Baum and Dittrich.
            part(
                [0.064 * s, 0.092, -0.130],
                [0.061 * s, 0.200, -0.153],
                0.047,
                0.047,
                0.8,
                0.025,
            );
            part(
                [0.060 * s, 0.205, -0.152],
                [0.034 * s, 0.400, -0.084],
                0.046,
                0.030,
                0.8,
                0.03,
            );
            // The upper lip is square from the front.
            part(
                [0.026 * s, 0.500, -0.020],
                [0.026 * s, 0.543, -0.024],
                0.029,
                0.025,
                1.0,
                0.03,
            );
            // The nostril: a stiff inner wing and a soft outer one.
            part(
                [0.042 * s, 0.450, 0.022],
                [0.038 * s, 0.505, 0.029],
                0.012,
                0.013,
                1.0,
                0.035,
            );
            part(
                [0.038 * s, 0.505, 0.029],
                [0.031 * s, 0.538, 0.010],
                0.013,
                0.012,
                1.0,
                0.025,
            );
            part(
                [0.051 * s, 0.462, 0.014],
                [0.052 * s, 0.505, -0.001],
                0.009,
                0.011,
                1.0,
                0.03,
            );
            part(
                [0.052 * s, 0.505, -0.001],
                [0.043 * s, 0.536, -0.008],
                0.011,
                0.012,
                1.0,
                0.025,
            );
        }
        for s in [1.0f32, -1.0] {
            // The root of the ear.
            put(
                HEAD,
                vec3(0.042 * s, 1.848, 1.070),
                vec3(0.044 * s, 1.846, 1.052),
                0.026,
                0.014,
                1.0,
                0.03,
            );
        }
        put(
            TAIL,
            vec3(0.0, 1.270, -0.690),
            vec3(0.0, 1.040, -0.785),
            0.044,
            0.022,
            1.0,
            0.05,
        );
        for (i, leg) in legs.iter().enumerate() {
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            let v = |x: f32, y: f32, z: f32| vec3(x * s, y, z);
            if let Some(blade) = leg.blade {
                put(
                    blade,
                    v(0.090, 1.360, 0.420),
                    v(0.145, 1.110, 0.600),
                    0.125,
                    0.122,
                    0.52,
                    0.14,
                );
                put(
                    blade,
                    v(0.130, 1.200, 0.334),
                    v(0.155, 1.010, 0.480),
                    0.120,
                    0.120,
                    0.56,
                    0.10,
                );
                put(
                    leg.upper,
                    v(0.148, 1.070, 0.630),
                    v(0.155, 0.930, 0.470),
                    0.112,
                    0.096,
                    0.72,
                    0.12,
                );
                // The breast muscle of this side, with a furrow to the other,
                // and the thick top of the forearm that runs up into it.
                put(
                    CHEST,
                    v(0.078, 1.130, 0.660),
                    v(0.098, 0.960, 0.560),
                    0.098,
                    0.082,
                    0.95,
                    0.05,
                );
                put(
                    leg.lower,
                    v(0.142, 0.930, 0.495),
                    v(0.146, 0.740, 0.482),
                    0.098,
                    0.056,
                    0.78,
                    0.10,
                );
            } else {
                put(
                    leg.upper,
                    v(0.105, 1.195, -0.420),
                    v(0.150, 0.990, -0.400),
                    0.215,
                    0.165,
                    0.58,
                    0.12,
                );
                put(
                    leg.upper,
                    v(0.105, 1.120, -0.620),
                    v(0.145, 0.840, -0.600),
                    0.165,
                    0.118,
                    0.62,
                    0.18,
                );
                put(
                    leg.upper,
                    v(0.143, 1.010, -0.380),
                    v(0.168, 0.940, -0.370),
                    0.112,
                    0.082,
                    0.66,
                    0.16,
                );
            }
            // From the forearm or gaskin to the hoof in one line, then the
            // tendon behind the cannon bone.
            let (line, tendon) = if leg.front {
                (&FORELEG, [v(0.130, 0.430, 0.456), v(0.126, 0.235, 0.446)])
            } else {
                (&HINDLEG, [v(0.134, 0.500, -0.698), v(0.131, 0.235, -0.668)])
            };
            for (a, b, t) in curve(line) {
                let bone = if t < 3.6 {
                    leg.lower
                } else if t < 8.0 {
                    leg.cannon
                } else {
                    leg.foot
                };
                let soft = if t < 0.3 { 0.05 } else { 0.0 };
                let (p, q) = (v(a[0], a[1], a[2]), v(b[0], b[1], b[2]));
                put(bone, p, q, a[3], b[3], a[4], soft);
            }
            put(
                leg.cannon, tendon[0], tendon[1], 0.0165, 0.0185, 0.80, 0.014,
            );
            if !leg.front {
                // The point of the hock and the cord above it.
                put(
                    leg.lower,
                    v(0.152, 0.800, -0.630),
                    v(0.136, 0.655, -0.745),
                    0.040,
                    0.019,
                    0.8,
                    0.035,
                );
                put(
                    leg.cannon,
                    v(0.136, 0.650, -0.740),
                    v(0.135, 0.520, -0.710),
                    0.026,
                    0.024,
                    0.85,
                    0.025,
                );
            }
            // One hoof: a wall all round that leans ahead by fifty degrees,
            // widest where it stands and flat below, and what it holds.
            let (x, z) = if leg.front {
                (0.125, 0.464)
            } else {
                (0.130, -0.640)
            };
            let f = |dx: f32, y: f32, dz: f32| v(x + dx, y, z + dz);
            const WALL: usize = 40;
            const THICK: f32 = 0.009;
            for k in 0..WALL {
                let (sin, cos) = (k as f32 / WALL as f32 * std::f32::consts::TAU).sin_cos();
                put(
                    leg.foot,
                    f(sin * 0.040, 0.086, 0.048 + cos * 0.036),
                    f(sin * 0.053, THICK, 0.080 + cos * 0.057),
                    THICK,
                    THICK,
                    1.0,
                    0.006,
                );
            }
            // Seen from below: a shallow sole inside the wall, and on it the
            // frog, a wedge from the heels towards the toe.
            for k in -3..=3 {
                let dx = 0.0145 * k as f32;
                let deep = 0.050 * (1.0 - (dx / 0.050).powi(2)).sqrt();
                put(leg.foot, f(dx, 0.024, 0.080 - deep), f(dx, 0.024, 0.080 + deep), 0.011, 0.011, 1.0, 0.006);
            }
            put(leg.foot, f(0.0, 0.015, 0.036), f(0.0, 0.016, 0.098), 0.015, 0.004, 1.0, 0.004);
            put(
                leg.foot,
                f(0.0, 0.085, 0.048),
                f(0.0, 0.040, 0.068),
                0.034,
                0.036,
                1.0,
                0.008,
            );
        }

        // Cut out of the finished head: nostrils, and the line of the mouth.
        let skull: Vec<Flesh> = flesh.iter().filter(|f| f.bone == HEAD).copied().collect();
        let mut hollows = Vec::new();
        let mut carve = |a: Vec3, b: Vec3, ra: f32, rb: f32, soft: f32| {
            hollows.push(Flesh {
                bone: HEAD,
                a,
                b,
                ra,
                rb,
                wide: 1.0,
                soft,
                flush: false,
            });
        };
        for s in [1.0f32, -1.0] {
            // Drawn from a photograph: a shallow oval, in it from the front the
            // fold of the inner wing, and round that behind the way in, a slit
            // above and wide below.
            let way = |ahead: f32| vec3(s, 0.0, 0.0) + down * ahead + brow * 0.45;
            let rim = |t: f32, u: f32, ahead: f32| surface(&skull, h(0.015 * s, t, u), way(ahead));
            let middle = rim(0.490, 0.006, 0.15) + way(0.15).normalize() * 0.0215;
            carve(middle, middle, 0.0270, 0.0270, 0.006);
            let bow = [
                (0.463, 0.024, 0.0045),
                (0.471, 0.009, 0.0072),
                (0.481, -0.003, 0.0095),
                (0.494, -0.007, 0.0112),
                (0.507, -0.005, 0.0086),
            ];
            // On the floor of the oval, not on the skin that was over it.
            let floor = |(t, u, _): (f32, f32, f32)| {
                rim(t, u, 0.10)
                    - way(0.10).normalize() * 0.0050 * ((t - 0.460) / 0.012).clamp(0.0, 1.0)
            };
            for w in bow.windows(2) {
                carve(floor(w[0]), floor(w[1]), w[0].2, w[1].2, 0.003);
            }
            let deep = rim(0.494, -0.007, 0.10);
            carve(deep, h(0.020 * s, 0.470, 0.002), 0.0130, 0.0105, 0.004);
        }
        // From corner to corner round the front of the lips.
        let lip: Vec<Vec3> = (-12..=12)
            .map(|i| {
                let a = i as f32 / 12.0;
                let from = h(
                    0.0,
                    0.500 - 0.056 * a.abs().powi(3),
                    -0.0500 - 0.014 * a * a,
                );
                let way = Vec3::X * (a * 1.5).sin() + down * (a * 1.5).cos();
                surface(&skull, from, way)
            })
            .collect();
        // The rolled edges of the lips above and below that line, and the chin.
        let mut raise = |a: Vec3, b: Vec3, ra: f32, rb: f32, soft: f32| {
            flesh.push(Flesh {
                bone: HEAD,
                a,
                b,
                ra,
                rb,
                wide: 1.0,
                soft,
                flush: false,
            });
        };
        let edge = |k: usize, u: f32| {
            let p = lip[k] + brow * u;
            p - (p - h(0.0, 0.44, -0.0520)).normalize() * 0.0065
        };
        for k in 0..lip.len() - 1 {
            raise(edge(k, 0.0105), edge(k + 1, 0.0105), 0.0088, 0.0088, 0.010);
            raise(
                edge(k, -0.0110),
                edge(k + 1, -0.0110),
                0.0125,
                0.0125,
                0.010,
            );
        }
        // The line itself, cut where the skin now is.
        let skull: Vec<Flesh> = flesh.iter().filter(|f| f.bone == HEAD).copied().collect();
        let middle = h(0.0, 0.44, -0.0520);
        let mut line: Vec<Vec3> = lip
            .iter()
            .map(|&p| surface(&skull, middle.lerp(p, 0.7), (p - middle).normalize()))
            .collect();
        for _ in 0..3 {
            let was = line.clone();
            for k in 1..was.len() - 1 {
                line[k] = (was[k - 1] + was[k] * 2.0 + was[k + 1]) * 0.25;
            }
        }
        for (k, w) in line.windows(2).enumerate() {
            // Shallow towards the corners.
            let r = |k: usize| 0.0043 - 0.0018 * (k as f32 / 12.0 - 1.0).abs().powi(4);
            hollows.push(Flesh {
                bone: HEAD,
                a: w[0],
                b: w[1],
                ra: r(k),
                rb: r(k + 1),
                wide: 1.0,
                soft: 0.0025,
                flush: false,
            });
        }
        let mut raise = |a: Vec3, b: Vec3, ra: f32, rb: f32, soft: f32| {
            flesh.push(Flesh {
                bone: HEAD,
                a,
                b,
                ra,
                rb,
                wide: 1.0,
                soft,
                flush: false,
            });
        };
        raise(
            h(0.0, 0.470, -0.078),
            h(0.0, 0.448, -0.082),
            0.029,
            0.022,
            0.025,
        );
        for s in [1.0f32, -1.0] {
            // The vein that crosses the cheek in front of the chewing muscle.
            let vein: Vec<Vec3> = [
                (0.300, 0.020),
                (0.317, -0.004),
                (0.317, -0.030),
                (0.300, -0.058),
                (0.282, -0.088),
                (0.274, -0.118),
            ]
            .map(|(t, u)| surface(&skull, h(0.0, t, u), Vec3::X * s) - Vec3::X * s * 0.0042)
            .to_vec();
            for w in vein.windows(2) {
                raise(w[0], w[1], 0.0002, 0.0020, 0.010);
            }
        }

        let mut locks = Vec::new();
        let own = |k: u64| dice(seed + 3, k);
        // The mane falls to one side.
        let mane = if own(1) < 0.5 { 1.0 } else { -1.0 };
        let crest = [
            (NAPE, vec3(0.0, 1.888, 1.030)),
            (NAPE, vec3(0.0, 1.765, 0.800)),
            (NECK, vec3(0.0, 1.640, 0.650)),
            (NECK, vec3(0.0, 1.530, 0.480)),
        ];
        let count = 460;
        for i in 0..count {
            let u = (i as f32 + own(100 + i)) / count as f32 * 3.0;
            let k = (u as usize).min(2);
            let root = crest[k].1.lerp(crest[k + 1].1, u - k as f32);
            locks.push(Lock {
                bone: crest[k].0,
                root: root + vec3(0.012 * mane * own(6700 + i), -0.004, 0.0),
                way: vec3(
                    mane * 0.9,
                    0.55 - 0.3 * own(7000 + i),
                    0.25 * (own(8300 + i) - 0.6),
                ),
                long: (0.17 + 0.24 * own(9600 + i))
                    * (0.75 + 0.35 * (u - 1.2).clamp(0.0, 1.0))
                    * (1.0 - 0.75 * (u - 2.2).clamp(0.0, 1.0))
                    + 0.03,
                wide: 0.016,
            });
        }
        for i in 0..64 {
            let a = own(2000 + i) - 0.5;
            locks.push(Lock {
                bone: HEAD,
                root: vec3(0.046 * a, 1.892, 1.095),
                way: vec3(a * 0.10, 0.15, 1.0),
                long: 0.14 + 0.12 * own(2100 + i),
                wide: 0.013,
            });
        }
        for i in 0..420 {
            let (a, d) = (own(3000 + i) * std::f32::consts::TAU, own(4300 + i));
            let at = vec3(0.0, 1.300, -0.700).lerp(vec3(0.0, 1.050, -0.795), d);
            let round = vec3(a.cos(), 0.0, a.sin()) * 0.024;
            locks.push(Lock {
                bone: TAIL,
                root: at + round,
                way: vec3(a.cos() * 0.20, -0.6, a.sin() * 0.12 - 0.10),
                long: 0.78 + 0.32 * own(5600 + i) - 0.10 * d,
                wide: 0.020,
            });
        }
        let mut plan = Self {
            name: "riding horse",
            seed,
            bones,
            flesh,
            hollows,
            legs,
            mass: 480.0,
            hip: 1.215,
            mouth: h(0.0, 0.500, -0.088),
            eyes: [h(0.0955, 0.178, 0.018), h(-0.0955, 0.178, 0.018)],
            eye_radius: 0.0225,
            sight: AnimalEye::Horse,
            gaze: vec3(0.86, 0.06, 0.50),
            lean: 0.6,
            ribs: 18,
            antlers: Vec::new(),
            locks,
            ear: [0.150, std::f32::consts::PI],
            easy: [0.14, 0.06, -0.10],
            high: [-0.06, -0.05, 0.06],
            graze: [1.25, 0.70, -1.30],
            bow: 0.35,
            flag: 0.55,
            gaits: vec![
                Gait {
                    name: "walk",
                    from: 0.0,
                    lands: [0.25, 0.75, 0.0, 0.5],
                    duty: 0.63,
                    lift: 0.07,
                    bob: [0.009, 2.0, 0.32],
                    rock: [-0.012, 2.0, 0.05],
                    arch: [0.0, 0.0],
                    sway: 0.022,
                    rush: 0.0,
                    stride: 1.0,
                    tip: 1.0,
                },
                Gait {
                    name: "trot",
                    from: 0.50,
                    lands: [0.5, 1.0, 0.0, 0.5],
                    duty: 0.42,
                    lift: 0.15,
                    bob: [0.028, 2.0, 0.21],
                    rock: [0.0, 2.0, 0.0],
                    arch: [0.0, 0.0],
                    sway: 0.0,
                    rush: 0.0,
                    stride: 1.0,
                    tip: 1.0,
                },
                // Three beats: a hind foot, a pair, and the leading forefoot.
                Gait {
                    name: "canter",
                    from: 2.1,
                    lands: [0.56, 0.30, 0.28, 0.0],
                    duty: 0.33,
                    lift: 0.15,
                    bob: [0.034, 1.0, 0.42],
                    rock: [0.075, 1.0, 0.10],
                    arch: [0.07, 0.95],
                    sway: 0.0,
                    rush: 0.25,
                    stride: 1.0,
                    tip: 1.0,
                },
                // Four beats, then all of it in the air, gathered.
                Gait {
                    name: "gallop",
                    from: 4.0,
                    lands: [0.50, 0.37, 0.13, 0.0],
                    duty: 0.215,
                    lift: 0.19,
                    bob: [0.026, 1.0, 0.34],
                    rock: [0.055, 1.0, 0.10],
                    arch: [0.11, 0.93],
                    sway: 0.0,
                    rush: 1.0,
                    stride: 1.0,
                    tip: 1.0,
                },
            ],
            skin: Skin::horse(seed, paint),
            paws: None,
            whiskers: (h(0.0, 0.500, -0.066), 0.060),
        };
        plan.sockets();
        plan.flush();
        plan.scale(0.96 + 0.09 * dice(seed, 3));
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gait::{Intent, Walker};

    fn assert_plan_sane(plan: &Plan) {
        assert!(!plan.bones.is_empty() && !plan.flesh.is_empty());
        for (i, b) in plan.bones.iter().enumerate() {
            assert!(b.head.is_finite() && b.tail.is_finite(), "bone {i} non-finite");
            if let Some(p) = b.parent {
                assert!(p < i, "bone {i} parent {p} not topological");
            }
        }
        for (i, f) in plan.flesh.iter().enumerate() {
            assert!(f.bone < plan.bones.len(), "flesh {i} bone oob");
            assert!(f.a.is_finite() && f.b.is_finite() && f.ra.is_finite() && f.rb.is_finite());
            assert!(f.ra > 0.0 && f.rb > 0.0 && f.wide > 0.0, "flesh {i} non-positive size");
        }
        // Bilateral symmetry of front and hind legs and eyes.
        for [l, r] in [[0, 1], [2, 3]] {
            let bl = plan.bones[plan.legs[l].foot];
            let br = plan.bones[plan.legs[r].foot];
            assert!((bl.tail.x + br.tail.x).abs() < 1e-4, "asymmetric foot x: {:?} vs {:?}", bl.tail, br.tail);
            assert!((bl.tail.y - br.tail.y).abs() < 1e-4);
            assert!((bl.tail.z - br.tail.z).abs() < 1e-4);
        }
        assert!((plan.eyes[0].x + plan.eyes[1].x).abs() < 1e-4);
        assert!((plan.eyes[0].y - plan.eyes[1].y).abs() < 1e-4);
        assert!((plan.eyes[0].z - plan.eyes[1].z).abs() < 1e-4);
    }

    #[test]
    fn horse_skeleton_symmetry_proportions_and_builds_differ() {
        let a = Plan::horse(1);
        let b = Plan::horse(42);
        assert_plan_sane(&a);
        assert_plan_sane(&b);

        assert!((1.30..=1.80).contains(&a.shoulder()), "horse shoulder {}", a.shoulder());
        assert!(a.mass > 300.0 && a.mass.is_finite());
        assert_eq!(a.gaits.len(), 4);
        for w in a.gaits.windows(2) {
            assert!(w[1].from > w[0].from, "gaits must order ascending by speed");
            assert!(w[1].duty < w[0].duty, "faster gaits must reduce stance duty");
        }
        assert!(
            (a.shoulder() - b.shoulder()).abs() > 1e-4 || a.bones[2].tail != b.bones[2].tail,
            "distinct seeds should vary horse proportions"
        );

        // Foreleg and hindleg spline segments must be finite and descend from top to fetlock.
        for leg in [&FORELEG, &HINDLEG] {
            let pts: Vec<_> = curve(leg).collect();
            assert!(!pts.is_empty());
            for (p, q, t) in &pts {
                assert!(t.is_finite() && p.iter().all(|v| v.is_finite()) && q.iter().all(|v| v.is_finite()));
                assert!(q[1] <= p[1] + 1e-4, "leg curve rose unexpectedly: {} -> {}", p[1], q[1]);
                assert!(p[3] > 0.0 && q[3] > 0.0);
            }
        }
    }

    #[test]
    fn horse_walker_gait_and_spine_stay_finite_and_articulate() {
        let plan = Plan::horse(7);
        let mut w = Walker::new(&plan, Vec3::ZERO, 0.0);
        let hooves0 = w.hooves();
        let mut max_hoof_travel = 0.0_f32;
        for _ in 0..120 {
            w.step(1.0 / 60.0, &Intent::go(2.8), |_| 0.0);
            let pose = w.pose();
            assert_eq!(pose.joints.len(), plan.bones.len());
            for (q, p) in &pose.joints {
                assert!(q.is_finite() && p.is_finite());
                assert!((q.length() - 1.0).abs() < 1e-3);
            }
            for (h0, h1) in hooves0.iter().zip(w.hooves()) {
                assert!(h1.is_finite());
                max_hoof_travel = max_hoof_travel.max(h1.distance(*h0));
            }
        }
        assert!(max_hoof_travel > 1.0, "expected real trot locomotion, got {max_hoof_travel}");
    }
}
