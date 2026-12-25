//! The white-tailed deer.

use crate::coat::Skin;
use crate::plan::{Flesh, Gait, Limb, Plan, bone, dice};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

impl Plan {
    /// A white-tailed doe: about a metre at the shoulder. No two seeds are
    /// quite the same size, build or colour.
    pub fn deer(seed: u64) -> Self {
        Self::white_tail(seed, false)
    }

    /// The buck: thicker neck, and antlers.
    pub fn buck(seed: u64) -> Self {
        Self::white_tail(seed, true)
    }

    fn white_tail(seed: u64, buck: bool) -> Self {
        use bone::*;
        let front = Limb {
            blade: Some(vec3(0.045, 0.965, 0.265)),
            joints: [
                vec3(0.088, 0.725, 0.425),
                vec3(0.092, 0.585, 0.275),
                vec3(0.080, 0.335, 0.300),
                vec3(0.076, 0.105, 0.290),
                vec3(0.078, 0.0, 0.335),
            ],
        };
        let hind = Limb {
            blade: None,
            joints: [
                vec3(0.075, 0.850, -0.440),
                vec3(0.115, 0.635, -0.285),
                vec3(0.080, 0.430, -0.560),
                vec3(0.078, 0.110, -0.520),
                vec3(0.080, 0.0, -0.470),
            ],
        };
        let neck = vec3(0.0, 0.845, 0.400);
        let nape = vec3(0.0, 1.075, 0.530);
        let poll = vec3(0.0, 1.305, 0.645);
        let nose = vec3(0.0, 1.195, 0.895);
        let loin = vec3(0.0, 0.900, -0.300);
        let back = vec3(0.0, 0.895, 0.020);
        let (bones, legs) = Self::frame(
            [loin, back, neck, nape, poll, nose],
            vec3(0.0, 0.900, -0.550),
            [vec3(0.052, 1.345, 0.625), vec3(0.150, 1.480, 0.590)],
            [vec3(0.0, 0.905, -0.590), vec3(0.0, 0.700, -0.675)],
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
            });
        };
        let stout = 0.94 + 0.12 * dice(seed, 1);
        let bull = if buck { 1.22 } else { 1.0 };
        // The trunk: ribs deep in front, the belly tucked up behind.
        put(
            CHEST,
            vec3(0.0, 0.735, 0.300),
            vec3(0.0, 0.725, 0.060),
            0.158,
            0.186,
            0.70 * stout,
            0.05,
        );
        put(
            CHEST,
            vec3(0.0, 0.862, 0.290),
            vec3(0.0, 0.845, 0.040),
            0.090,
            0.092,
            0.72,
            0.08,
        );
        put(
            CHEST,
            vec3(0.0, 0.700, 0.345),
            vec3(0.0, 0.600, 0.180),
            0.080,
            0.050,
            0.85,
            0.07,
        );
        put(
            LOIN,
            vec3(0.0, 0.725, 0.060),
            vec3(0.0, 0.755, -0.220),
            0.186,
            0.158,
            0.78 * stout,
            0.05,
        );
        put(
            LOIN,
            vec3(0.0, 0.845, 0.040),
            vec3(0.0, 0.850, -0.280),
            0.092,
            0.092,
            0.90,
            0.08,
        );
        put(
            PELVIS,
            vec3(0.0, 0.770, -0.230),
            vec3(0.0, 0.810, -0.450),
            0.150,
            0.128,
            0.90,
            0.07,
        );
        put(
            PELVIS,
            vec3(0.0, 0.855, -0.300),
            vec3(0.0, 0.835, -0.530),
            0.088,
            0.076,
            1.05,
            0.07,
        );
        // The neck is oval, thick where it leaves the shoulders.
        put(
            CHEST,
            vec3(0.0, 0.815, 0.250),
            vec3(0.0, 0.850, 0.395),
            0.140,
            0.115 * bull,
            0.62,
            0.10,
        );
        put(
            NECK,
            vec3(0.0, 0.850, 0.395),
            vec3(0.0, 1.070, 0.526),
            0.115 * bull,
            0.070 * bull,
            0.66,
            0.03,
        );
        put(
            NAPE,
            vec3(0.0, 1.070, 0.526),
            vec3(0.0, 1.255, 0.630),
            0.070 * bull,
            0.055 * bull,
            0.76,
            0.03,
        );
        // The head: braincase, cheeks, a long narrow muzzle, the jaw below.
        put(
            HEAD,
            vec3(0.0, 1.300, 0.640),
            vec3(0.0, 1.292, 0.712),
            0.056,
            0.053,
            0.98,
            0.03,
        );
        put(
            HEAD,
            vec3(0.0, 1.292, 0.705),
            vec3(0.0, 1.228, 0.842),
            0.050,
            0.027,
            0.86,
            0.025,
        );
        put(
            HEAD,
            vec3(0.0, 1.228, 0.842),
            vec3(0.0, 1.206, 0.882),
            0.027,
            0.0205,
            0.95,
            0.012,
        );
        put(
            HEAD,
            vec3(0.0, 1.240, 0.655),
            vec3(0.0, 1.196, 0.838),
            0.050,
            0.018,
            0.92,
            0.05,
        );
        for s in [1.0f32, -1.0] {
            let v = |x: f32, y: f32, z: f32| vec3(x * s, y, z);
            // Brow and cheekbone over the eye.
            put(
                HEAD,
                v(0.036, 1.314, 0.696),
                v(0.032, 1.292, 0.744),
                0.018,
                0.012,
                1.0,
                0.018,
            );
            put(
                HEAD,
                v(0.034, 1.262, 0.700),
                v(0.020, 1.236, 0.790),
                0.019,
                0.014,
                1.0,
                0.02,
            );
            // The root of the ear.
            put(
                HEAD,
                v(0.046, 1.332, 0.630),
                v(0.060, 1.356, 0.622),
                0.021,
                0.016,
                1.0,
                0.015,
            );
        }
        put(
            TAIL,
            vec3(0.0, 0.865, -0.575),
            vec3(0.0, 0.700, -0.632),
            0.030,
            0.014,
            1.30,
            0.03,
        );
        for (i, leg) in legs.iter().enumerate() {
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            let v = |x: f32, y: f32, z: f32| vec3(x * s, y, z);
            if let Some(blade) = leg.blade {
                put(
                    blade,
                    v(0.058, 0.880, 0.275),
                    v(0.080, 0.745, 0.385),
                    0.066,
                    0.076,
                    0.58,
                    0.07,
                );
                put(
                    blade,
                    v(0.074, 0.810, 0.220),
                    v(0.086, 0.690, 0.320),
                    0.064,
                    0.066,
                    0.60,
                    0.07,
                );
                put(
                    leg.upper,
                    v(0.086, 0.725, 0.395),
                    v(0.092, 0.605, 0.285),
                    0.066,
                    0.052,
                    0.74,
                    0.05,
                );
                // The forearm tapers to the knee; below it is bone and tendon.
                put(
                    leg.lower,
                    v(0.092, 0.600, 0.280),
                    v(0.082, 0.410, 0.293),
                    0.050,
                    0.0215,
                    0.80,
                    0.02,
                );
                put(
                    leg.lower,
                    v(0.082, 0.410, 0.293),
                    v(0.080, 0.340, 0.300),
                    0.0205,
                    0.0205,
                    0.95,
                    0.004,
                );
                put(
                    leg.cannon,
                    v(0.080, 0.338, 0.301),
                    v(0.079, 0.270, 0.297),
                    0.0205,
                    0.0150,
                    0.95,
                    0.004,
                );
                put(
                    leg.cannon,
                    v(0.079, 0.270, 0.296),
                    v(0.076, 0.135, 0.290),
                    0.0150,
                    0.0145,
                    0.86,
                    0.003,
                );
            } else {
                // The haunch carries most of the muscle of a deer.
                put(
                    leg.upper,
                    v(0.066, 0.815, -0.395),
                    v(0.090, 0.690, -0.345),
                    0.118,
                    0.092,
                    0.60,
                    0.08,
                );
                put(
                    leg.upper,
                    v(0.068, 0.790, -0.495),
                    v(0.084, 0.640, -0.455),
                    0.094,
                    0.074,
                    0.66,
                    0.08,
                );
                put(
                    leg.upper,
                    v(0.090, 0.700, -0.330),
                    v(0.108, 0.640, -0.298),
                    0.074,
                    0.048,
                    0.70,
                    0.06,
                );
                put(
                    leg.lower,
                    v(0.104, 0.640, -0.335),
                    v(0.088, 0.500, -0.488),
                    0.064,
                    0.026,
                    0.68,
                    0.04,
                );
                put(
                    leg.lower,
                    v(0.088, 0.500, -0.488),
                    v(0.080, 0.440, -0.552),
                    0.0245,
                    0.0205,
                    0.80,
                    0.005,
                );
                // The tendon behind, and the point of the hock.
                put(
                    leg.lower,
                    v(0.090, 0.570, -0.500),
                    v(0.080, 0.462, -0.582),
                    0.013,
                    0.011,
                    0.8,
                    0.018,
                );
                put(
                    leg.cannon,
                    v(0.080, 0.458, -0.578),
                    v(0.080, 0.380, -0.562),
                    0.0150,
                    0.0150,
                    0.85,
                    0.012,
                );
                put(
                    leg.cannon,
                    v(0.080, 0.432, -0.556),
                    v(0.079, 0.330, -0.548),
                    0.0205,
                    0.0160,
                    0.84,
                    0.006,
                );
                put(
                    leg.cannon,
                    v(0.079, 0.330, -0.548),
                    v(0.078, 0.135, -0.523),
                    0.0160,
                    0.0150,
                    0.84,
                    0.003,
                );
            }
            // Fetlock, dewclaws, and two hooves side by side.
            let z = if leg.front { 0.290 } else { -0.520 };
            let f = |x: f32, y: f32, dz: f32| v(0.077 + x, y, z + dz);
            put(
                leg.cannon,
                f(0.0, 0.135, -0.001),
                f(0.0, 0.108, -0.001),
                0.0148,
                0.0185,
                0.90,
                0.003,
            );
            put(
                leg.foot,
                f(0.0, 0.105, 0.001),
                f(0.0, 0.052, 0.024),
                0.0180,
                0.0160,
                0.96,
                0.004,
            );
            for t in [-1.0f32, 1.0] {
                put(
                    leg.foot,
                    f(0.011 * t, 0.046, 0.022),
                    f(0.0125 * t, 0.013, 0.036),
                    0.0135,
                    0.0135,
                    0.80,
                    0.005,
                );
                put(
                    leg.foot,
                    f(0.0125 * t, 0.012, 0.036),
                    f(0.008 * t, 0.006, 0.066),
                    0.0125,
                    0.0055,
                    0.80,
                    0.004,
                );
                put(
                    leg.foot,
                    f(0.012 * t, 0.082, -0.016),
                    f(0.013 * t, 0.070, -0.022),
                    0.0065,
                    0.0045,
                    0.9,
                    0.005,
                );
            }
        }

        let mut antlers = Vec::new();
        if buck {
            // One beam each side, sweeping out and forward, tines standing up.
            let tines = 2 + (dice(seed, 2) * 3.0) as usize;
            for s in [1.0f32, -1.0] {
                let beam = |t: f32| {
                    vec3(
                        s * (0.030 + 0.190 * (t * 2.0).min(1.0).powf(0.8)
                            - 0.075 * (t - 0.5).max(0.0) * 2.0),
                        1.345 + 0.190 * (t * 1.7).min(1.0).powf(0.7) + 0.015 * t,
                        0.655 - 0.085 * (t * 3.1).min(1.57).sin() + 0.290 * t * t,
                    )
                };
                antlers.push(
                    (0..=36)
                        .map(|i| {
                            let t = i as f32 / 36.0;
                            (beam(t), 0.0135 * (1.0 - 0.72 * t))
                        })
                        .collect(),
                );
                for k in 0..=tines {
                    let own = dice(seed, 10 + k as u64 + if s > 0.0 { 0 } else { 40 });
                    let t = 0.10 + 0.72 * k as f32 / tines as f32;
                    let (root, tall) = (
                        beam(t),
                        if k == 0 {
                            0.075
                        } else {
                            0.165 - 0.030 * k as f32
                        } * (0.85 + 0.3 * own),
                    );
                    let lean = vec3(-s * 0.18, 1.0, 0.12 + 0.2 * (own - 0.5));
                    antlers.push(
                        (0..=6)
                            .map(|i| {
                                let u = i as f32 / 6.0;
                                let bend = vec3(-s * 0.02 * u * u, 0.0, 0.02 * u * u);
                                (root + lean * tall * u + bend, 0.0085 * (1.0 - 0.80 * u))
                            })
                            .collect(),
                    );
                }
            }
        }
        let mut plan = Self {
            name: if buck {
                "white-tailed buck"
            } else {
                "white-tailed doe"
            },
            seed,
            bones,
            flesh,
            hollows: Vec::new(),
            legs,
            mass: 62.0,
            hip: 0.85,
            mouth: vec3(0.0, 1.178, 0.872),
            eyes: [vec3(0.0385, 1.291, 0.7245), vec3(-0.0385, 1.291, 0.7245)],
            eye_radius: 0.0165,
            sight: AnimalEye::Deer,
            gaze: vec3(0.88, 0.05, 0.47),
            lean: 0.4,
            ribs: 13,
            antlers,
            locks: Vec::new(),
            ear: [0.187, 2.35],
            easy: [0.22, 0.10, -0.22],
            high: [-0.06, -0.05, 0.06],
            graze: [1.40, 0.66, -1.12],
            bow: 1.0,
            flag: 2.2,
            gaits: vec![
                Gait {
                    name: "walk",
                    from: 0.0,
                    lands: [0.25, 0.75, 0.0, 0.5],
                    duty: 0.64,
                    lift: 0.09,
                    bob: [0.010, 2.0, 0.32],
                    rock: [-0.012, 2.0, 0.05],
                    arch: [0.0, 0.0],
                    sway: 0.020,
                    rush: 0.0,
                    stride: 1.0,
                    tip: 1.0,
                },
                Gait {
                    name: "trot",
                    from: 0.55,
                    lands: [0.5, 1.0, 0.0, 0.5],
                    duty: 0.43,
                    lift: 0.16,
                    bob: [0.026, 2.0, 0.215],
                    rock: [0.0, 2.0, 0.0],
                    arch: [0.0, 0.0],
                    sway: 0.0,
                    rush: 0.0,
                    stride: 1.0,
                    tip: 1.0,
                },
                // A deer flies twice a stride: stretched out, and gathered.
                Gait {
                    name: "gallop",
                    from: 3.2,
                    lands: [0.60, 0.48, 0.0, 0.10],
                    duty: 0.24,
                    lift: 0.22,
                    bob: [0.040, 2.0, 0.15],
                    rock: [0.085, 1.0, 0.17],
                    arch: [0.24, 0.95],
                    sway: 0.0,
                    rush: 1.0,
                    stride: 1.0,
                    tip: 1.0,
                },
            ],
            skin: Skin::white_tail(seed),
            paws: None,
            whiskers: (Vec3::ZERO, 0.0),
        };
        plan.sockets();
        plan.scale((if buck { 1.06 } else { 0.97 }) * (0.95 + 0.1 * dice(seed, 3)));
        plan
    }
}
