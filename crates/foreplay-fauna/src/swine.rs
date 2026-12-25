//! Pigs: the farm sow, and the wild boar she comes from.
//!
//! The sow is 0.84 m at the shoulder. Her head comes from eight photographs
//! (`tools/marks/pig.json`, mean miss 5 pixels). The boar has the same bones:
//! a longer, straighter face, high narrow shoulders and hardly any rump.

use crate::paws::{On, Row, Skull};
use crate::plan::{Lock, Plan, bone::*, dice};
use crate::stock::{Hoof, Muzzle, Sheet, gaits};
use crate::stock_coat::{Coat, Kind, Sty};
use On::{Fore, Hind, Mid, Side};
use bevy_math::vec3;
use foreplay_eyes::AnimalEye;

/// Millimetres: out, ahead of the front teeth, up from their line. `long`
/// stretches the face in front of the eyes.
#[rustfmt::skip]
fn head(long: f32, boar: bool) -> Vec<Row> {
    let k = f32::from(u8::from(boar));
    let mut rows: Vec<Row> = vec![
        // The snout: a round beam on a deep face.
        (Mid(HEAD), [0.0, -130.0, 46.0 + 6.0 * k], [0.0, -8.0 + 8.0 * (1.0 - k), 24.0 + 16.0 * k], 58.0 - 6.0 * k, 34.0 + 5.0 * k, 0.98, 20.0),
        (Mid(HEAD), [0.0, -130.0, 60.0], [0.0, -235.0, 98.0 - 8.0 * k], 60.0, 86.0, 1.0, 26.0),
        (Mid(HEAD), [0.0, -235.0, 108.0 - 8.0 * k], [0.0, -285.0, 118.0 - 6.0 * k], 82.0, 76.0, 1.0, 26.0),
        // Lower jaw and chin.
        (Mid(HEAD), [0.0, -150.0, -20.0 + 20.0 * k], [0.0, -28.0 - 9.0 * k, -36.0 + 27.0 * k], 58.0 - 14.0 * k, 28.0 - 7.0 * k, 1.20, 20.0),
        // Cheeks and jowls: the jaw falls away steeply behind the chin.
        (Mid(HEAD), [0.0, -140.0, -40.0 + 38.0 * k], [0.0, -250.0, -92.0 + 92.0 * k], 48.0 - 2.0 * k, 88.0 - 28.0 * k, 1.15, 40.0),
        (Side(HEAD), [40.0, -116.0 - 22.0 * k, 24.0], [66.0 - 20.0 * k, -250.0, 18.0 + 4.0 * k], 40.0, 72.0 - 12.0 * k, 0.92, 40.0),
        (Mid(HEAD), [0.0, -180.0, -10.0 + 18.0 * k], [0.0, -290.0, -20.0 + 38.0 * k], 54.0, 84.0 - 14.0 * k, 1.12, 40.0),
        // The brow over the eye, and the cheekbone under it.
        if boar {
            (Side(HEAD), [47.0, -140.0, 130.0], [58.0, -182.0, 137.0], 9.0, 14.0, 1.0, 24.0)
        } else {
            (Side(HEAD), [44.0, -146.0, 122.0], [58.0, -192.0, 130.0], 9.0, 14.0, 1.0, 38.0)
        },
        (Side(HEAD), [50.0, -120.0, 70.0], [66.0, -190.0, 78.0], 12.0, 18.0, 1.0, 30.0),
        // Root of the ear: a boar's is thick with muscle.
        if boar {
            (Side(HEAD), [46.0, -240.0, 150.0], [64.0, -234.0, 172.0], 30.0, 17.0, 1.0, 34.0)
        } else {
            (Side(HEAD), [40.0, -246.0, 116.0], [52.0, -242.0, 128.0], 24.0, 16.0, 1.0, 30.0)
        },
        // Folds of skin over the disc.
        (Mid(HEAD), [-24.0, 18.0 - 10.0 * k, 50.0 + 22.0 * k], [24.0, 18.0 - 10.0 * k, 50.0 + 22.0 * k], 7.0, 7.0, 1.0, 14.0),
        (Mid(HEAD), [-22.0, -2.0 - 8.0 * k, 54.0 + 20.0 * k], [22.0, -2.0 - 8.0 * k, 54.0 + 20.0 * k], 6.0, 6.0, 1.0, 13.0),
    ];
    // The disc: a flat plate that leans back below, thicker at its rim, and
    // hardly wider than the snout behind it.
    let k = 0.86 + 0.08 * k;
    let half = |u: f32| 47.0 * (1.0 - ((u - 37.0) / 45.0).powi(2)).max(0.0).sqrt();
    let (on, low) = if boar { (18.0, 37.0) } else { (30.0, 16.0) };
    let at = |x: f32, u: f32| [x * k, on + 17.0 * (u / 78.0), low + (u - 37.0) * k];
    for i in 0..=16 {
        let u = 2.0 + 70.0 * i as f32 / 16.0;
        let w = (half(u) - 9.0).max(6.0);
        rows.push((Mid(HEAD), at(-w, u), at(w, u), 7.2 * k, 7.2 * k, 1.0, 7.0));
    }
    for i in 0..40 {
        let p = |i: usize| {
            let (s, c) = (i as f32 / 40.0 * std::f32::consts::TAU).sin_cos();
            // A notch in the middle of its lower edge.
            let dip = 3.5 * (-(c * 4.0).powi(2)).exp() * f32::from(u8::from(s < 0.0));
            at(39.5 * c, 37.0 + (37.0 - dip) * s)
        };
        rows.push((Mid(HEAD), p(i), p(i + 1), 7.9 * k, 7.9 * k, 1.0, 5.0));
        // It sits on the end of the beam.
        let q = |i: usize| p(i).map(|v| v * 0.90);
        let back = |[x, z, u]: [f32; 3]| [x, z - 17.0, u + 4.0];
        rows.push((Mid(HEAD), back(q(i)), back(q(i + 1)), 8.4, 8.4, 1.0, 9.0));
    }
    if boar {
        // The pouch that a tusk lifts.
        rows.push((Side(HEAD), [36.0, -52.0, 14.0], [40.0, -74.0, 12.0], 14.0, 16.0, 1.0, 14.0));
    }
    for (_, a, b, ..) in &mut rows {
        (*a, *b) = (stretch(*a, long), stretch(*b, long));
    }
    rows
}

/// A longer snout; what lies behind the eyes moves back with them.
fn stretch([x, z, y]: [f32; 3], long: f32) -> [f32; 3] {
    [
        x,
        (z + 130.0).max(0.0) * long + (z + 130.0).min(0.0) - 130.0 - 170.0 * (long - 1.0),
        y,
    ]
}

/// Trunk and shoulders. `boar` 0 is the sow, 1 the wild one.
#[rustfmt::skip]
fn body(boar: f32, tail: Vec<Row>) -> Vec<Row> {
    let w = 1.0 - 0.20 * boar;
    let up = 0.085 * boar;
    let tuck = 0.045 * boar;
    let mut all: Vec<Row> = vec![
        // Trunk: a sow is higher over the hips than over the shoulders.
        (Mid(CHEST), [0.0, 0.562 + up * 0.8, 0.300], [0.0, 0.592 + up * 0.4, 0.060], 0.224 + 0.008 * boar - 0.2 * tuck, 0.236 - 0.2 * tuck, 0.88 * w, 0.06),
        (Mid(LOIN), [0.0, 0.592 + up * 0.4, 0.060], [0.0, 0.612, -0.210], 0.236 - 0.2 * tuck, 0.242 - tuck, 0.96 * w, 0.03),
        (Mid(PELVIS), [0.0, 0.612, -0.210], [0.0, 0.640 - 0.030 * boar, -0.430], 0.242 - tuck, 0.215 - 0.5 * tuck, 0.98 * w, 0.03),
        (Mid(PELVIS), [0.0, 0.670 - 0.030 * boar, -0.400], [0.0, 0.615, -0.575], 0.170, 0.120, 1.22 * w, 0.09),
        // The ridge of the back; on a boar it climbs to the shoulders.
        (Mid(LOIN), [0.0, 0.742 + 0.6 * up, 0.000], [0.0, 0.792 - 0.040 * boar, -0.290], 0.095, 0.100, 1.10 * w, 0.10),
        (Mid(CHEST), [0.0, 0.650 + 2.56 * up, 0.260], [0.0, 0.728 + 0.82 * up, 0.000], 0.105, 0.095, 0.95 * w, 0.10),
        // Belly.
        (Mid(LOIN), [0.0, 0.436 + 1.4 * tuck, 0.110], [0.0, 0.466 + 0.86 * tuck, -0.190], 0.118, 0.120, 1.30 * w, 0.10),
        // Neck, as thick as the trunk and level with it below: no throat shows
        // between the jowls and the breast.
        (Mid(CHEST), [0.0, 0.552 + up, 0.300], [0.0, 0.548 + up, 0.500], 0.226, 0.202, 0.82 * w, 0.13),
        (Mid(NECK), [0.0, 0.548 + up, 0.500], [0.0, 0.565 + up * 0.7, 0.620], 0.202, 0.168, 0.88 * w, 0.05),
        (Mid(NAPE), [0.0, 0.565 + up * 0.7, 0.620], [0.0, 0.590 + up * 0.5, 0.700], 0.168, 0.135, 0.95, 0.05),
        (Mid(CHEST), [0.0, 0.460 + up, 0.440], [0.0, 0.420 + up, 0.330], 0.115, 0.105, 1.10 * w, 0.10),
        // Shoulder and arm. A sow's run upright and hardly taper, or their ends
        // would show as creases on skin this smooth.
        if boar > 0.5 {
            (Fore(0), [0.090 * w, 0.600 + 1.8 * up, 0.260], [0.158 * w, 0.470 + 0.4 * up, 0.350], 0.150, 0.126, 0.70, 0.12)
        } else {
            (Fore(0), [0.134, 0.580, 0.270], [0.134, 0.465, 0.365], 0.136, 0.134, 0.72, 0.14)
        },
        if boar > 0.5 {
            (Fore(1), [0.158 * w, 0.480, 0.370], [0.158 * w, 0.365, 0.285], 0.102, 0.088, 0.78, 0.14)
        } else {
            (Fore(1), [0.154, 0.470, 0.375], [0.154, 0.400, 0.332], 0.092, 0.086, 0.78, 0.14)
        },
        // The arm runs down into the leg, and the ham into the shank.
        (Fore(2), [0.160 * w, 0.400, 0.300], [0.150 * w, 0.250, 0.297], 0.082 - 0.014 * boar, 0.040, 0.86, 0.08),
        (Hind(2), [0.150 * w, 0.390, -0.420], [0.145 * w, 0.255, -0.535], 0.094 - 0.014 * boar, 0.044, 0.80, 0.08),
        // Ham.
        if boar > 0.5 {
            (Hind(1), [0.095 * w, 0.605, -0.400], [0.150 * w, 0.430, -0.350], 0.170, 0.122, 0.74, 0.12)
        } else {
            (Hind(1), [0.116, 0.600, -0.400], [0.116, 0.450, -0.360], 0.168, 0.164, 0.76, 0.14)
        },
        if boar > 0.5 {
            (Hind(1), [0.105 * w, 0.550, -0.520], [0.144 * w, 0.345, -0.490], 0.115, 0.088, 0.78, 0.12)
        } else {
            (Hind(1), [0.124, 0.540, -0.520], [0.124, 0.375, -0.490], 0.128, 0.124, 0.80, 0.14)
        },
        (Hind(2), [0.145 * w, 0.320, -0.520], [0.142 * w, 0.250, -0.582], 0.020, 0.018, 0.8, 0.030),
        (Hind(3), [0.142 * w, 0.248, -0.580], [0.141 * w, 0.190, -0.570], 0.022, 0.019, 0.9, 0.020),
    ];
    if boar < 0.5 {
        // Two rows of seven teats.
        for i in 0..7 {
            let z = 0.230 - 0.100 * i as f32;
            all.push((Side(if i < 2 { CHEST } else { LOIN }), [0.066, 0.374, z], [0.072, 0.346, z], 0.012, 0.0075, 1.0, 0.014));
        }
    }
    all.extend(tail);
    all
}

/// A tail that rolls into a ring.
fn curl() -> Vec<Row> {
    let at = |t: f32| {
        let a = 7.6 * (t - 0.22).max(0.0);
        [
            0.034 * a.sin() * (1.0 - 0.3 * t),
            0.690 - 0.045 * t + 0.032 * (1.0 - a.cos()),
            -0.655 - 0.080 * t.min(0.3) / 0.3 - 0.045 * t,
        ]
    };
    (0..26)
        .map(|i| {
            let [a, b] = [i, i + 1].map(|i| i as f32 / 26.0);
            let r = |t: f32| 0.0165 * (1.0 - 0.62 * t);
            (
                Mid(TAIL),
                at(a),
                at(b),
                r(a),
                r(b),
                1.0,
                if i < 3 { 0.03 } else { 0.0 },
            )
        })
        .collect()
}

/// The tail of a boar hangs and ends in a tuft.
fn straight() -> Vec<Row> {
    vec![
        (
            Mid(TAIL),
            [0.0, 0.690, -0.600],
            [0.0, 0.600, -0.690],
            0.024,
            0.016,
            1.0,
            0.04,
        ),
        (
            Mid(TAIL),
            [0.0, 0.600, -0.690],
            [0.0, 0.380, -0.735],
            0.016,
            0.008,
            1.0,
            0.0,
        ),
    ]
}

/// The mane that stands along the neck and the shoulders, and the tail's tuft.
fn bristles(seed: u64) -> Vec<Lock> {
    let own = |k: u64| dice(seed + 5, k);
    // Along the ridge: height, ahead, and the bone that carries it.
    let ridge = [
        (0.800, 0.700, NAPE),
        (0.850, 0.580, NAPE),
        (0.900, 0.440, NECK),
        (0.945, 0.280, CHEST),
        (0.915, 0.100, CHEST),
        (0.870, -0.080, LOIN),
        (0.850, -0.260, LOIN),
    ];
    let mut all: Vec<Lock> = (0..620)
        .map(|i| {
            let t = own(i) * 5.999;
            let (a, b) = (ridge[t as usize], ridge[t as usize + 1]);
            let out = own(1000 + i) * 2.0 - 1.0;
            let high = 1.0 - (t / 6.0 - 0.36).abs();
            Lock {
                bone: a.2,
                root: vec3(
                    0.030 * out,
                    a.0 + (b.0 - a.0) * t.fract() - 0.020,
                    a.1 + (b.1 - a.1) * t.fract(),
                ),
                way: vec3(out * 0.5, 1.0, -0.75 + 0.5 * (own(2000 + i) - 0.5)),
                long: (0.050 + 0.045 * own(3000 + i)) * high,
                wide: 0.005,
            }
        })
        .collect();
    all.extend((0..50).map(|i| {
        let a = own(4000 + i) * std::f32::consts::TAU;
        Lock {
            bone: TAIL,
            root: vec3(a.cos() * 0.006, 0.440 - 0.060 * own(4100 + i), -0.730),
            way: vec3(a.cos() * 0.35, -1.0, a.sin() * 0.3),
            long: 0.07 + 0.06 * own(4200 + i),
            wide: 0.005,
        }
    }));
    all
}

const FORELEG: [[f32; 5]; 8] = [
    [0.164, 0.365, 0.285, 0.090, 0.82],
    [0.156, 0.285, 0.290, 0.070, 0.90],
    [0.149, 0.220, 0.299, 0.053, 0.96],
    [0.146, 0.180, 0.303, 0.047, 1.00],
    [0.144, 0.130, 0.300, 0.038, 1.05],
    [0.143, 0.096, 0.298, 0.037, 1.12],
    [0.143, 0.070, 0.306, 0.033, 1.20],
    [0.143, 0.052, 0.320, 0.029, 1.30],
];

const HINDLEG: [[f32; 5]; 8] = [
    [0.155, 0.405, -0.350, 0.108, 0.72],
    [0.150, 0.330, -0.450, 0.096, 0.80],
    [0.145, 0.268, -0.525, 0.068, 0.86],
    [0.142, 0.222, -0.555, 0.049, 0.92],
    [0.140, 0.155, -0.548, 0.039, 1.00],
    [0.140, 0.106, -0.540, 0.037, 1.10],
    [0.140, 0.075, -0.528, 0.033, 1.20],
    [0.140, 0.052, -0.512, 0.029, 1.30],
];

impl Plan {
    /// A grown sow. The seed picks her colour.
    pub fn pig(seed: u64) -> Self {
        Self::pig_of(seed, Sty::pick(seed))
    }

    /// A sow of the breed you choose.
    pub fn pig_of(seed: u64, breed: Sty) -> Self {
        let lop = breed.lop();
        Self::swine(seed, "pig", Kind::Pig(breed), lop)
    }

    /// A wild boar, a grown male: tusks, a mane of bristles, a dark coat.
    pub fn boar(seed: u64) -> Self {
        Self::swine(seed, "boar", Kind::Boar, false)
    }

    fn swine(seed: u64, name: &'static str, kind: Kind, lop: bool) -> Self {
        let wild = kind == Kind::Boar;
        let boar = f32::from(u8::from(wild));
        let long = 1.0 + 0.24 * boar;
        let far = |p: [f32; 3]| stretch(p, long);
        let w = 1.0 - 0.20 * boar;
        let leg = |l: [[f32; 5]; 8]| {
            l.map(|[x, y, z, r, k]| [x * w, y, z, r * (1.10 - 0.10 * boar), k])
                .to_vec()
        };
        let skull = Skull {
            rows: &[],
            big: 0.00114 * (1.0 + 0.12 * boar),
            tip: [36.0, 38.0],
            nose: if wild { [0.470, 1.000] } else { [0.400, 0.975] },
            lean: if wild { 0.42 } else { 0.50 },
        };
        let mut flesh = body(boar, if wild { straight() } else { curl() });
        flesh.extend(skull.place(&head(long, wild)));
        Self::cloven(
            seed,
            Sheet {
                name,
                sight: AnimalEye::Pig,
                coat: Coat {
                    kind,
                    bull: false,
                    poll: [far([0.0, -275.0, 0.0])[1], 130.0],
                    nose: [30.0, 38.0],
                },
                skull,
                spine: [
                    [0.0, 0.700, -0.340],
                    [0.0, 0.700, 0.020],
                    [0.0, 0.625 + 0.015 * boar, 0.470],
                    [0.0, 0.625 + 0.035 * boar, 0.600],
                ],
                rump: [0.0, 0.680, -0.560],
                tail: if wild {
                    [[0.0, 0.660, -0.640], [0.0, 0.380, -0.735]]
                } else {
                    [[0.0, 0.690, -0.630], [0.0, 0.660, -0.760]]
                },
                fore: [
                    [0.070 * w, 0.775, 0.200],
                    [0.150 * w, 0.520, 0.400],
                    [0.162 * w, 0.375, 0.270],
                    [0.146 * w, 0.190, 0.302],
                    [0.143 * w, 0.080, 0.300],
                    [0.143 * w, 0.000, 0.362],
                ],
                hind: [
                    [0.100 * w, 0.600, -0.400],
                    [0.160 * w, 0.410, -0.300],
                    [0.142 * w, 0.238, -0.560],
                    [0.140 * w, 0.084, -0.532],
                    [0.140 * w, 0.000, -0.470],
                ],
                flesh,
                lines: [leg(FORELEG), leg(HINDLEG)],
                joints: [[2.7, 5.7]; 2],
                hooves: [
                    Hoof {
                        half: 0.0175,
                        long: 0.066,
                        high: 0.040,
                        apart: 0.038,
                        dew: [0.060, 0.082, 0.0115],
                    },
                    Hoof {
                        half: 0.0165,
                        long: 0.064,
                        high: 0.039,
                        apart: 0.036,
                        dew: [0.062, 0.080, 0.0110],
                    },
                ],
                poll: far([0.0, -275.0, 130.0]),
                nose: [0.0, 30.0, 38.0],
                ear: if wild {
                    [far([60.0, -236.0, 174.0]), far([128.0, -244.0, 262.0])]
                } else if lop {
                    [[62.0, -226.0, 180.0], [118.0, -96.0, 128.0]]
                } else {
                    [[76.0, -212.0, 130.0], [50.0, -198.0, 284.0]]
                },
                muzzle: Muzzle::Disc(
                    if wild {
                        [17.0, 0.0, 42.0]
                    } else {
                        [16.0, 12.0, 20.0]
                    },
                    9.2,
                ),
                lips: (
                    [
                        if wild {
                            [0.0, -52.0, -2.0]
                        } else {
                            [0.0, -42.0, -6.0]
                        },
                        if wild {
                            far([0.0, -128.0, 22.0])
                        } else {
                            [0.0, -70.0, -14.0]
                        },
                    ],
                    if wild {
                        [2.2, 6.0, 7.0]
                    } else {
                        [0.7, 0.3, 0.4]
                    },
                ),
                eye: far([18.0, -150.0, 106.0]),
                mouth: [0.0, 20.0, 0.0],
                whiskers: ([0.0, -40.0, 10.0], 0.0),
                horn: if wild {
                    // The tusks of the lower jaw, bent up outside the lip.
                    vec![
                        ([36.0, -50.0, 2.0], 9.0),
                        ([50.0, -44.0, 16.0], 8.5),
                        ([60.0, -44.0, 34.0], 7.0),
                        ([63.0, -52.0, 52.0], 4.6),
                        ([60.0, -62.0, 64.0], 1.2),
                    ]
                } else {
                    Vec::new()
                },
                ear_cup: [
                    if wild { 0.44 } else { 0.35 },
                    if wild { 1.75 } else { 1.45 },
                ],
                eye_radius: if wild { 0.0145 } else { 0.0168 },
                deep: 0.68,
                gaze: [0.80, 0.10, 0.60],
                mass: if wild { 110.0 } else { 210.0 },
                lean: if wild { 0.22 } else { 0.04 },
                ribs: 14,
                locks: if wild { bristles(seed) } else { Vec::new() },
                easy: [0.06, 0.04, 0.0],
                high: [-0.10, -0.06, 0.05],
                graze: [0.80, 0.40, -0.90],
                bow: 0.35,
                flag: 0.4,
                gaits: gaits(1.0, 0.88),
                size: 1.0 + 0.04 * boar,
            },
        )
    }
}
