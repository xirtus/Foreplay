//! The white-tailed deer.

use crate::coat::Skin;
use crate::muscle::surface;
use crate::paws::{On, Skull};
use crate::plan::{Flesh, Gait, Limb, Plan, bone, bone::HEAD, dice, mirror};
use On::{Mid, Side};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

const MM: f32 = 0.001;

/// How much bigger the head is carried than its marks were solved.
const BIG: f32 = 1.09;

/// Places in millimetres: out from the middle, ahead of the front teeth, up.
/// Solved from eight photographs of living deer (`tools/marks/deer.json`).
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    // A tenth bigger beside the body than the eight photographs of heads said:
    // from nose to ear a doe measures a third of her height.
    big: BIG * MM,
    tip: [18.0, 30.0],
    nose: [1.082, 0.808],
    lean: 0.38,
    rows: &[
    // The braincase, and the forehead between the eyes.
    (Mid(HEAD), [0.0, -230.0, 84.0], [0.0, -184.0, 85.0], 41.0, 40.0, 1.04, 18.0),
    (Mid(HEAD), [0.0, -196.0, 84.0], [0.0, -128.0, 67.0], 38.0, 31.0, 1.28, 18.0),
    // The long bridge.
    (Mid(HEAD), [0.0, -128.0, 66.0], [0.0, -40.0, 42.0], 31.0, 22.0, 0.98, 16.0),
    (Mid(HEAD), [0.0, -52.0, 30.0], [0.0, -4.0, 28.0], 25.0, 20.0, 1.18, 14.0),
    // Lips, wider than the bridge over them.
    (Side(HEAD), [12.0, -5.0, 19.0], [18.0, -42.0, 13.0], 13.0, 18.0, 1.0, 10.0),
    (Mid(HEAD), [0.0, -20.0, -5.0], [0.0, -48.0, -5.0], 10.0, 15.0, 1.45, 8.0),
    // The jaw, deep at the back where the cheek teeth grind.
    (Mid(HEAD), [0.0, -48.0, -4.0], [0.0, -138.0, -4.0], 16.0, 27.0, 1.00, 14.0),
    (Side(HEAD), [11.0, -90.0, 10.0], [21.0, -177.0, 6.0], 21.0, 32.0, 1.0, 20.0),
    (Side(HEAD), [14.0, -72.0, 28.0], [25.0, -157.0, 38.0], 20.0, 27.0, 1.0, 18.0),
    // The orbit stands out from the skull like a bracket.
    (Side(HEAD), [36.0, -140.0, 88.0], [44.0, -177.0, 94.0], 9.0, 13.0, 1.0, 13.0),
    (Side(HEAD), [30.0, -116.0, 54.0], [42.0, -183.0, 60.0], 14.0, 17.0, 1.0, 14.0),
    // The root of the ear.
    (Side(HEAD), [46.0, -234.0, 96.0], [60.0, -246.0, 106.0], 21.0, 18.0, 1.0, 13.0),
    // The fur of the throat.
    (Mid(HEAD), [0.0, -156.0, -2.0], [0.0, -220.0, 16.0], 36.0, 46.0, 1.05, 20.0),
    // The broad nose.
    (Mid(HEAD), [0.0, 3.0, 38.0], [0.0, 5.0, 28.0], 13.0, 12.0, 1.85, 7.0),
    ],
};

/// The middle of the pupil on the skull, for the coat round the eye.
pub(crate) const PUPIL: Vec3 = Vec3::new(56.0, 80.0, -159.0);

impl Plan {
    /// A white-tailed doe: about a metre at the shoulder. No two seeds are
    /// quite the same size, build or colour.
    pub fn deer(seed: u64) -> Self {
        Self::white_tail(seed, false).0
    }

    /// The buck: thicker neck, and antlers.
    pub fn buck(seed: u64) -> Self {
        Self::white_tail(seed, true).0
    }

    /// The same deer in another season: 0 in the short summer coat, 1 in the long
    /// grey one of winter, and between them in patches of both.
    pub fn in_winter(mut self, much: f32) -> Self {
        self.skin.winter = much.clamp(0.0, 1.0);
        self
    }

    /// A doe as the photographs show her, with her coat still on: her legs are
    /// those of the elk too.
    pub(crate) fn doe_in_her_coat(seed: u64) -> Self {
        Self::white_tail(seed, false).1
    }

    /// The deer, and the same one as it was drawn, not yet out of its coat.
    fn white_tail(seed: u64, buck: bool) -> (Self, Self) {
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
        // Middle of the neck where it leaves the chest, and halfway up. From ear
        // to withers it measures four fifths of the head on photographs.
        let (root, half) = (vec3(0.0, 0.808, 0.412), vec3(0.0, 0.978, 0.541));
        let neck = vec3(0.0, 0.835, 0.395);
        let nape = half + vec3(0.0, 0.010, -0.006);
        let on = |p: [f32; 3]| Vec3::from_array(SKULL.at(p));
        let poll = on([0.0, -242.0, 80.0]);
        let nose = on([0.0, 18.0, 30.0]);
        let loin = vec3(0.0, 0.900, -0.300);
        let back = vec3(0.0, 0.895, 0.020);
        let (bones, legs) = Self::frame(
            [loin, back, neck, nape, poll, nose],
            vec3(0.0, 0.900, -0.550),
            [on([58.0, -246.0, 100.0]), on([166.0, -292.0, 186.0])],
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
                flush: false,
            });
        };
        let stout = 0.94 + 0.12 * dice(seed, 1);
        // From slender, 0, to stout, 1, as they grow.
        let build = dice(seed, 5);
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
            root,
            0.140,
            0.107 * bull,
            0.62,
            0.10,
        );
        put(NECK, root, half, 0.107 * bull, 0.079 * bull, 0.66, 0.03);
        put(
            NAPE,
            half,
            // Up under the back of the skull, not behind the ears.
            on([0.0, -214.0, 42.0]),
            0.079 * bull,
            0.060 * bull,
            0.76,
            0.03,
        );
        // The head, on the measured skull.
        let mut skull = Vec::new();
        for (on, a, b, ra, rb, wide, soft) in SKULL.head() {
            for side in 0..=usize::from(matches!(on, Side(_))) {
                let at = |p| {
                    let p = Vec3::from_array(p);
                    if side == 0 { p } else { mirror(p) }
                };
                put(HEAD, at(a), at(b), ra, rb, wide, soft);
                skull.push(Flesh {
                    bone: HEAD,
                    a: at(a),
                    b: at(b),
                    ra,
                    rb,
                    wide,
                    soft,
                    flush: false,
                });
            }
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
        // They were drawn on the head before it was measured against the body.
        let burr = |p: Vec3| {
            let nose = |[y, z]: [f32; 2]| vec3(0.0, y, z);
            nose(SKULL.nose) + (p - vec3(0.0, 1.195, 0.895)) * BIG
        };
        if buck {
            // One beam each side, sweeping out and forward, tines standing up.
            let tines = 2 + (dice(seed, 2) * 3.0) as usize;
            for s in [1.0f32, -1.0] {
                let beam = |t: f32| {
                    burr(vec3(
                        s * (0.038 + 0.190 * (t * 2.0).min(1.0).powf(0.8)
                            - 0.075 * (t - 0.5).max(0.0) * 2.0),
                        1.350 + 0.190 * (t * 1.7).min(1.0).powf(0.7) + 0.015 * t,
                        0.700 - 0.085 * (t * 3.1).min(1.57).sin() + 0.290 * t * t,
                    ))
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
            mass: 66.0 + 12.0 * build,
            hip: 0.85,
            mouth: on([0.0, -18.0, -17.0]),
            eyes: [vec3(0.0385, 1.291, 0.7245), vec3(-0.0385, 1.291, 0.7245)],
            eye_radius: 0.0165 * BIG,
            sight: AnimalEye::Deer,
            gaze: vec3(0.83, 0.05, 0.55),
            lean: 0.4,
            ribs: 13,
            antlers,
            locks: Vec::new(),
            ear: [0.212 * BIG, 2.35],
            easy: [0.22, 0.10, -0.22],
            high: [-0.06, -0.05, 0.06],
            graze: [1.40, 0.45, -1.00],
            bow: 1.8,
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
        plan.carve(
            &skull,
            &SKULL,
            [[15.0, 13.0, 34.0], [21.0, 3.0, 36.0], [28.0, -7.0, 41.0]],
            [-13.0, -52.0, 3.0],
            0.62,
        );
        let drawn = plan.clone();
        plan.bare(build);
        let out = plan.gaze.normalize();
        let eye = surface(&skull, on([42.0, -159.0, 79.0]), out) - out * 0.52 * plan.eye_radius;
        plan.eyes = [eye, mirror(eye)];
        plan.sockets();
        plan.scale((if buck { 1.00 } else { 0.90 }) * (0.95 + 0.1 * dice(seed, 3)));
        (plan, drawn)
    }

    /// The body without its coat: the outline was read off photographs with the
    /// hair on. `build` runs from 0, slender, to 1, stout.
    fn bare(&mut self, build: f32) {
        use bone::*;
        // Below the thigh the hair is too short to count.
        let thin = |f: &Flesh| f.bone >= LEGS && f.ra < 0.03;
        let bare = self.flesh.clone();
        self.undress(0.011);
        for (f, was) in self.flesh.iter_mut().zip(bare) {
            if thin(&was) {
                *f = was;
                f.soft = f.soft.max(
                    if f.bone >= LEGS && f.ra < 0.0135 && f.rb < 0.012 && f.a.y > 0.4 {
                        0.045
                    } else {
                        0.008
                    },
                );
            } else if was.bone >= LEGS && was.rb < 0.03 {
                f.rb = was.rb;
            }
            if f.bone <= CHEST {
                f.wide *= if f.bone == CHEST { 0.78 } else { 0.73 } + 0.22 * build;
            } else if f.bone >= LEGS && f.ra > 0.045 {
                // Shoulder and haunch lie closer to the ribs.
                f.wide *= 0.74 + 0.20 * build;
                f.a.x *= 0.88 + 0.10 * build;
                f.b.x *= 0.94 + 0.05 * build;
            }
        }
        self.flush();
        self.run_on();
        // Neck and nape are one round that tapers evenly, or a ring shows
        // where they meet.
        let of = |bone| self.flesh.iter().position(|f| f.bone == bone).unwrap();
        let (low, high) = (self.flesh[of(NECK)].clone(), self.flesh[of(NAPE)].clone());
        const PIECES: usize = 10;
        let at = |t: f32| {
            let bow = |a: f32, b: f32, c: f32| {
                a * (1.0 - t) * (1.0 - 2.0 * t) + b * 4.0 * t * (1.0 - t) + c * t * (2.0 * t - 1.0)
            };
            let to = |a: Vec3, b: Vec3, c: Vec3| vec3(0.0, bow(a.y, b.y, c.y), bow(a.z, b.z, c.z));
            (to(low.a, low.b, high.b), bow(low.ra, low.rb, high.rb))
        };
        let round = (0..PIECES).map(|i| {
            let t = i as f32 / PIECES as f32;
            let ((a, ra), (b, rb)) = (at(t), at((i + 1) as f32 / PIECES as f32));
            Flesh {
                bone: if t < 0.5 { NECK } else { NAPE },
                a,
                b,
                ra,
                rb,
                wide: low.wide + (high.wide - low.wide) * (t + 0.05),
                soft: if i == 0 { low.soft } else { -low.soft },
                flush: true,
            }
        });
        let first = of(NECK);
        let round: Vec<_> = round.collect();
        self.flesh.retain(|f| f.bone != NECK && f.bone != NAPE);
        self.flesh.splice(first..first, round);
    }
}
