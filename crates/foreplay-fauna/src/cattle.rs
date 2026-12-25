//! Cattle: the farm cow, her bull and her calf.
//!
//! Measured on a grown dairy cow of 1.43 m at the withers. The head comes from
//! eleven photographs (`tools/marks/cow.json`, mean miss 5 pixels).

use crate::flesh::FOLD;
use crate::paws::{On, Row, Skull};
use crate::plan::{Lock, Plan, bone::*, dice};
use crate::stock::{Hoof, Muzzle, Sheet, gaits};
use crate::stock_coat::{Breed, Coat, Kind};
use On::{Fore, Hind, Mid, Side};
use bevy_math::vec3;
use foreplay_eyes::AnimalEye;

/// Millimetres: out, ahead of the front teeth, up from their line.
#[rustfmt::skip]
const HEAD_ROWS: &[Row] = &[
    // The muzzle: a broad blunt box.
    (Mid(HEAD), [0.0, -62.0, 40.0], [0.0, -27.0, 37.0], 47.0, 44.0, 1.58, 14.0),
    (Side(HEAD), [43.0, -46.0, 52.0], [38.0, -18.0, 47.0], 28.0, 26.0, 1.0, 16.0),
    (Side(HEAD), [45.0, -70.0, 12.0], [39.0, -20.0, 13.0], 28.0, 24.0, 1.0, 18.0),
    // Lower lip and chin.
    (Mid(HEAD), [0.0, -90.0, -30.0], [0.0, -48.0, -30.0], 33.0, 28.0, 1.75, 14.0),
    // The bridge of the nose and the jaw under it.
    (Mid(HEAD), [0.0, -62.0, 48.0], [0.0, -265.0, 92.0], 46.0, 70.0, 1.30, 26.0),
    (Mid(HEAD), [0.0, -90.0, 6.0], [0.0, -290.0, 12.0], 54.0, 94.0, 1.06, 26.0),
    // Forehead, broad and flat, and the poll.
    (Mid(HEAD), [0.0, -265.0, 88.0], [0.0, -430.0, 111.0], 70.0, 72.0, 1.50, 30.0),
    (Side(HEAD), [42.0, -275.0, 120.0], [52.0, -430.0, 142.0], 38.0, 46.0, 1.0, 34.0),
    (Side(HEAD), [13.0, -440.0, 154.0], [15.0, -466.0, 152.0], 50.0, 46.0, 1.0, 30.0),
    // Over the eye, and the cheekbone that runs back from under it.
    (Side(HEAD), [78.0, -224.0, 131.0], [94.0, -306.0, 137.0], 18.0, 22.0, 1.0, 46.0),
    (Side(HEAD), [70.0, -172.0, 60.0], [98.0, -282.0, 82.0], 13.0, 18.0, 1.0, 44.0),
    (Side(HEAD), [102.0, -282.0, 86.0], [102.0, -400.0, 98.0], 17.0, 18.0, 1.0, 30.0),
    // The great chewing muscle, and the jaw to its corner.
    (Side(HEAD), [54.0, -296.0, 0.0], [60.0, -385.0, 2.0], 72.0, 66.0, 0.74, 36.0),
    (Side(HEAD), [36.0, -230.0, -38.0], [50.0, -370.0, -46.0], 26.0, 38.0, 0.8, 34.0),
    // Cheek muscle behind the corner of the mouth.
    (Side(HEAD), [52.0, -110.0, 0.0], [66.0, -220.0, 8.0], 25.0, 32.0, 1.0, 26.0),
    // Root of the ear.
    (Side(HEAD), [92.0, -428.0, 120.0], [112.0, -434.0, 112.0], 24.0, 18.0, 1.0, 44.0),
];

const fn skull(tip: [f32; 2], nose: [f32; 2], lean: f32, big: f32) -> Skull {
    Skull {
        rows: HEAD_ROWS,
        big: big * 0.001,
        tip,
        nose,
        lean,
    }
}

/// How an animal of the kind is built, 1 for a dairy cow in every number.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Build {
    /// Width of the trunk, and the flesh on rump and shoulder.
    pub stout: f32,
    pub meat: f32,
    /// Depth of the neck and the crest on it.
    pub neck: f32,
    pub crest: f32,
    pub udder: f32,
    pub dewlap: f32,
    /// Thickness of the legs.
    pub leg: f32,
    pub lean: f32,
    pub mass: f32,
    pub size: f32,
}

#[rustfmt::skip]
pub(crate) fn body(b: &Build) -> Vec<Row> {
    let (w, m, n) = (b.stout, b.meat, b.neck);
    // Flesh where a lean one has hollows.
    let fat = m - 1.0;
    // The hips and the hollow of the flank show on a dairy cow only.
    let lean = (1.0 - 4.0 * fat).clamp(0.0, 1.0);
    let mut all: Vec<Row> = vec![
        // The trunk: narrow at the heart, a great round belly, square behind.
        (Mid(CHEST), [0.0, 1.030, 0.440], [0.0, 1.000, 0.120], 0.345, 0.392, 0.63 * w, 0.06),
        (Mid(LOIN), [0.0, 1.000, 0.120], [0.0, 0.980, -0.230], 0.392, 0.402, 0.80 * w, 0.03),
        (Mid(LOIN), [0.0, 0.980, -0.230], [0.0, 1.070, -0.480], 0.402, 0.305, 0.83 * w, 0.03),
        (Mid(PELVIS), [0.0, 1.070, -0.480], [0.0, 1.150, -0.760], 0.305, 0.200, 0.70 * w, 0.05),
        // Withers, the straight back, and the level rump.
        (Mid(CHEST), [0.0, 1.322, 0.360], [0.0, 1.316, 0.060], 0.078, 0.078, 0.95, 0.12),
        (Mid(LOIN), [0.0, 1.316, 0.060], [0.0, 1.334, -0.470], 0.078, 0.080, 1.70, 0.11),
        (Mid(PELVIS), [0.0, 1.334, -0.470], [0.0, 1.382, -0.770], 0.082, 0.060, 1.45, 0.09),
        // Hooks and pins, and the lines between them.
        (Side(PELVIS), [0.160, 1.312, -0.480], [0.206 + 0.018 * lean, 1.276 + 0.014 * lean, -0.530 + 0.015 * lean], 0.076 - 0.012 * lean, 0.060 - 0.013 * lean, 1.0, 0.16 - 0.06 * lean),
        (Side(PELVIS), [0.192 + 0.030 * lean, 1.284 + 0.010 * lean, -0.530 + 0.018 * lean], [0.110, 1.312, -0.780], 0.050 - 0.020 * lean, 0.046, 1.0, 0.10),
        (Side(PELVIS), [0.100, 1.305, -0.780], [0.104, 1.280, -0.800], 0.050, 0.046, 1.0, 0.06),
        // The breast between the shoulders.
        (Mid(CHEST), [0.0, 0.900, 0.670], [0.0, 0.745, 0.510], 0.168, 0.150, 1.05 * w, 0.14),
        // The neck: deep, thin and flat.
        (Mid(CHEST), [0.0, 1.150, 0.460], [0.0, 1.175, 0.720], 0.250 * n, 0.200 * n, 0.52, 0.14),
        (Mid(NECK), [0.0, 1.185, 0.720], [0.0, 1.290, 1.000], 0.200 * n, 0.146 * n, 0.50, 0.05),
        (Mid(NAPE), [0.0, 1.290, 1.000], [0.0, 1.390, 1.162], 0.146 * n, 0.104, 0.66, 0.05),
        // The dewlap, a fold of skin from the throat to the knees.
        (Mid(NAPE), [0.0, 1.225, 1.110], [0.0, 1.070, 0.980], 0.070, 0.090 * b.dewlap, 0.34, 0.06),
        (Mid(NECK), [0.0, 1.070, 0.965], [0.0, 0.870, 0.815], 0.090 * b.dewlap, 0.105 * b.dewlap, 0.36, 0.09),
        (Mid(CHEST), [0.0, 0.870, 0.815], [0.0, 0.715, 0.600], 0.105 * b.dewlap, 0.090 * b.dewlap, 0.46, 0.12),
        // The tail lies flat between the pins.
        (Mid(TAIL), [0.0, 1.422, -0.765], [0.0, 1.335, -0.862], 0.036, 0.029, 1.0, 0.05),
        (Mid(TAIL), [0.0, 1.335, -0.862], [0.0, 0.760, -0.892], 0.026, 0.012, 1.0, 0.02),
        // Shoulder blade, its two muscles, the arm.
        (Fore(0), [0.100, 1.270, 0.330], [0.170, 1.020, 0.560], 0.115, 0.112, 0.57 * w, 0.12),
        (Fore(0), [0.150, 1.120, 0.270], [0.172, 0.900, 0.400], 0.125, 0.112, 0.58 * w, 0.12),
        (Fore(1), [0.164, 1.000, 0.575], [0.164, 0.850, 0.460], 0.105, 0.098, 0.70 * w, 0.14),
        // Rump and thigh: flat on a dairy cow.
        (Hind(1), [0.115, 1.170, -0.560], [0.175, 0.920, -0.450], 0.165, 0.130, 0.62 * w, 0.12),
        (Hind(1), [0.110, 1.160, -0.705], [0.155, 0.800, -0.680], 0.120 + 0.05 * fat, 0.095 + 0.05 * fat, 0.62 * m, 0.14),
        (Hind(1), [0.165, 0.960, -0.440], [0.190, 0.840, -0.440], 0.100, 0.076, 0.70, 0.14),
        // The fold of skin from the flank to the knee.
        (Side(PELVIS), [0.205, 0.900, -0.330], [0.200, 0.790, -0.420], 0.040, 0.040, 0.6, 0.12),
        // The cord above the hock.
        (Hind(2), [0.160, 0.740, -0.720], [0.150, 0.575, -0.842], 0.022, 0.021, 0.8, 0.040),
        (Hind(3), [0.150, 0.565, -0.840], [0.150, 0.440, -0.800], 0.028, 0.025, 0.85, 0.025),
        // The knee: a square front, and the small bone that stands out behind.
        (Fore(3), [0.152, 0.480, 0.468], [0.150, 0.415, 0.466], 0.040, 0.037, 1.10, 0.055),
        (Fore(3), [0.152, 0.478, 0.412], [0.151, 0.446, 0.404], 0.018, 0.016, 0.9, 0.045),
        // Tendons behind the cannon bones.
        (Fore(3), [0.150, 0.370, 0.424], [0.148, 0.170, 0.420], 0.018, 0.022, 0.8, 0.014),
        (Hind(3), [0.150, 0.420, -0.796], [0.150, 0.180, -0.768], 0.018, 0.022, 0.8, 0.014),
    ];
    if lean > 0.0 {
        all.push((Side(LOIN), [0.305, 1.190, -0.290], [0.300, 1.140, -0.390], 0.070 * lean, 0.062 * lean, FOLD, -0.10));
    }
    if b.crest > 0.0 {
        let c = b.crest;
        all.extend([
            (Mid(CHEST), [0.0, 1.340, 0.330], [0.0, 1.355, 0.600], 0.130 * c, 0.150 * c, 0.86, 0.12),
            (Mid(NECK), [0.0, 1.355, 0.600], [0.0, 1.380, 0.860], 0.150 * c, 0.130 * c, 0.86, 0.10),
            (Mid(NAPE), [0.0, 1.380, 0.860], [0.0, 1.440, 1.060], 0.130 * c, 0.080 * c, 0.86, 0.09),
        ] as [Row; 3]);
    }
    if b.udder > 0.0 {
        let u = b.udder;
        all.extend([
            (Side(PELVIS), [0.076, 0.655, -0.470], [0.080, 0.685, -0.640], 0.130 * u, 0.132 * u, 1.0, 0.035),
            (Side(PELVIS), [0.060, 0.755, -0.290], [0.072, 0.700, -0.420], 0.050 * u, 0.110 * u, 1.0, 0.06),
            (Side(PELVIS), [0.078, 0.668 - 0.124 * u, -0.460], [0.083, 0.600 - 0.124 * u, -0.455], 0.015, 0.011, 1.0, 0.014),
            (Side(PELVIS), [0.066, 0.682 - 0.130 * u, -0.610], [0.068, 0.618 - 0.130 * u, -0.610], 0.015, 0.011, 1.0, 0.014),
        ] as [Row; 4]);
    }
    all
}

pub(crate) const FORELEG: [[f32; 5]; 11] = [
    [0.176, 0.850, 0.415, 0.138, 0.66],
    [0.170, 0.720, 0.425, 0.106, 0.72],
    [0.162, 0.590, 0.440, 0.072, 0.80],
    [0.154, 0.480, 0.452, 0.058, 0.88],
    [0.151, 0.420, 0.455, 0.057, 0.90],
    [0.149, 0.350, 0.450, 0.035, 1.00],
    [0.148, 0.250, 0.446, 0.031, 1.06],
    [0.147, 0.190, 0.442, 0.035, 1.06],
    [0.147, 0.145, 0.438, 0.043, 1.06],
    [0.147, 0.110, 0.462, 0.039, 1.12],
    [0.147, 0.085, 0.482, 0.040, 1.16],
];

pub(crate) const HINDLEG: [[f32; 5]; 11] = [
    [0.195, 0.850, -0.470, 0.110, 0.66],
    [0.182, 0.745, -0.590, 0.142, 0.60],
    [0.168, 0.655, -0.680, 0.114, 0.62],
    [0.156, 0.575, -0.758, 0.076, 0.70],
    [0.152, 0.500, -0.784, 0.056, 0.78],
    [0.151, 0.415, -0.772, 0.036, 0.94],
    [0.150, 0.300, -0.760, 0.031, 1.02],
    [0.150, 0.205, -0.754, 0.040, 1.00],
    [0.150, 0.155, -0.750, 0.043, 1.04],
    [0.150, 0.115, -0.724, 0.038, 1.12],
    [0.150, 0.085, -0.702, 0.039, 1.16],
];

impl Sheet {
    /// From a grown animal to a young one: the trunk shrinks more than the
    /// legs do, and the head least.
    fn grow_down(&mut self) {
        let small = |[x, y, z]: [f32; 3]| {
            let y = if y < 0.80 {
                0.655 * y
            } else {
                0.524 + 0.47 * (y - 0.80)
            };
            [0.52 * x, y, 0.49 * z]
        };
        let was = self.skull.at(self.poll);
        let now = small(was);
        let k = 0.64;
        for i in 0..2 {
            let nose = self.skull.nose[i];
            self.skull.nose[i] = now[i + 1] + (nose - was[i + 1]) * k;
        }
        self.skull.big *= k;
        for p in self
            .spine
            .iter_mut()
            .chain(&mut self.tail)
            .chain(&mut self.fore)
            .chain(&mut self.hind)
        {
            *p = small(*p);
        }
        self.rump = small(self.rump);
        for (_, a, b, ra, rb, _, soft) in &mut self.flesh {
            (*a, *b) = (small(*a), small(*b));
            (*ra, *rb, *soft) = (*ra * 0.47, *rb * 0.47, *soft * 0.5);
        }
        for p in self.lines.iter_mut().flatten() {
            let [x, y, z] = small([p[0], p[1], p[2]]);
            *p = [x, y, z, p[3] * 0.57, p[4]];
        }
        for h in &mut self.hooves {
            for v in [&mut h.half, &mut h.long, &mut h.high, &mut h.apart] {
                *v *= 0.56;
            }
            h.dew = [h.dew[0] * 0.65, h.dew[1] * 0.53, h.dew[2] * 0.5];
        }
        for l in &mut self.locks {
            let [_, y, z] = small(l.root.to_array());
            l.root = if l.bone == HEAD {
                let d = l.root - vec3(0.0, was[1], was[2]);
                vec3(0.0, now[1], now[2]) + d * k
            } else {
                vec3(l.root.x * 0.6, y, z)
            };
            l.long *= 0.55;
            l.wide *= 0.7;
        }
        // A round forehead over a short face, great eyes, great ears.
        self.flesh.push((
            Mid(HEAD),
            self.skull.at([0.0, -290.0, 116.0]),
            self.skull.at([0.0, -400.0, 132.0]),
            0.078 * k,
            0.084 * k,
            1.22,
            0.02,
        ));
        self.eye_radius *= 0.77;
        self.ear[1] = [self.ear[1][0] * 1.06, self.ear[1][1], self.ear[1][2]];
        self.horn.clear();
        self.whiskers.1 *= 0.7;
    }
}

impl Plan {
    /// A grown cow. The seed picks her breed and her marks.
    pub fn cow(seed: u64) -> Self {
        Self::cow_of(seed, Breed::pick(seed))
    }

    /// A cow of the breed you choose.
    pub fn cow_of(seed: u64, breed: Breed) -> Self {
        let beef = breed.beef();
        let build = Build {
            stout: 1.0 + 0.14 * beef,
            meat: 1.0 + 0.45 * beef,
            neck: 1.0 + 0.10 * beef,
            crest: 0.0,
            udder: 1.28 - 0.52 * beef,
            dewlap: 1.0 + 0.10 * beef,
            leg: 1.0 + 0.06 * beef,
            lean: 0.62 - 0.22 * beef,
            mass: 640.0,
            size: breed.size(),
        };
        Self::kine(seed, "cow", breed, &build)
    }

    /// Her calf at two months: all legs, with a big head on a short neck.
    pub fn calf(seed: u64, breed: Breed) -> Self {
        let build = Build {
            stout: 0.86,
            meat: 1.05,
            neck: 0.86,
            crest: 0.0,
            udder: 0.0,
            dewlap: 0.55,
            leg: 1.0,
            lean: 0.45,
            mass: 85.0,
            size: breed.size(),
        };
        Self::kine(seed, "calf", breed, &build)
    }

    /// A bull: a crest on his neck, heavier in front than behind.
    pub fn bull(seed: u64, breed: Breed) -> Self {
        let beef = breed.beef();
        let build = Build {
            stout: 1.16 + 0.10 * beef,
            meat: 1.40 + 0.35 * beef,
            neck: 1.34,
            crest: 1.0,
            udder: 0.0,
            dewlap: 1.15,
            leg: 1.20,
            lean: 0.62,
            mass: 980.0,
            size: breed.size() * 1.07,
        };
        Self::kine(seed, "bull", breed, &build)
    }

    fn kine(seed: u64, name: &'static str, breed: Breed, b: &Build) -> Self {
        let own = |k: u64| dice(seed + 3, k);
        let bull = b.crest > 0.0;
        // The switch at the end of the tail.
        let mut locks: Vec<Lock> = (0..130)
            .map(|i| {
                let (a, d) = (own(3000 + i) * std::f32::consts::TAU, own(3300 + i));
                Lock {
                    bone: TAIL,
                    root: vec3(
                        a.cos() * 0.014,
                        0.980 - 0.290 * d * d,
                        -0.900 + a.sin() * 0.014,
                    ),
                    way: vec3(a.cos() * 0.30, -1.0, a.sin() * 0.24),
                    long: 0.16 + 0.15 * own(3600 + i),
                    wide: 0.012,
                }
            })
            .collect();
        let skull = skull(
            [16.0, 40.0],
            [1.100, 1.555],
            0.66,
            if bull { 1.09 } else { 1.04 },
        );
        let poll = skull.at([0.0, -455.0, 196.0]);
        for i in 0..breed.curls() {
            let a = own(4000 + i) * 2.0 - 1.0;
            let back = own(4400 + i);
            locks.push(Lock {
                bone: HEAD,
                root: vec3(
                    0.075 * a,
                    poll[1] - 0.015 - 0.012 * a.abs(),
                    poll[2] - 0.02 + 0.06 * back,
                ),
                way: vec3(
                    a * 0.9 + 0.6 * (own(4800 + i) - 0.5),
                    0.55,
                    0.9 * back + 0.2,
                ),
                long: breed.fringe() * (0.6 + 0.6 * own(5200 + i)),
                wide: if breed == Breed::Highland {
                    0.009
                } else {
                    0.006
                },
            });
        }
        let mut sheet = Sheet {
            name,
            sight: AnimalEye::Cow,
            coat: Coat {
                kind: Kind::Cow(breed),
                bull,
                poll: [-440.0, 130.0],
                nose: [0.0, 40.0],
            },
            skull,
            spine: [
                [0.0, 1.300, -0.440],
                [0.0, 1.265, 0.060],
                [0.0, 1.175, 0.720],
                [0.0, 1.300, 1.000],
            ],
            rump: [0.0, 1.300, -0.800],
            tail: [[0.0, 1.360, -0.830], [0.0, 0.760, -0.930]],
            fore: [
                [0.075, 1.370, 0.300],
                [0.172, 0.985, 0.610],
                [0.176, 0.830, 0.410],
                [0.151, 0.430, 0.452],
                [0.147, 0.150, 0.438],
                [0.147, 0.000, 0.556],
            ],
            hind: [
                [0.120, 1.150, -0.620],
                [0.195, 0.850, -0.420],
                [0.152, 0.540, -0.800],
                [0.150, 0.160, -0.750],
                [0.150, 0.000, -0.632],
            ],
            flesh: body(b),
            lines: [FORELEG, HINDLEG]
                .map(|l| l.map(|[x, y, z, r, w]| [x, y, z, r * b.leg, w]).to_vec()),
            joints: [[3.6, 8.0]; 2],
            hooves: [
                Hoof {
                    half: 0.031,
                    long: 0.128,
                    high: 0.076,
                    apart: 0.064,
                    dew: [0.116, 0.143, 0.0115],
                },
                Hoof {
                    half: 0.029,
                    long: 0.126,
                    high: 0.074,
                    apart: 0.060,
                    dew: [0.118, 0.145, 0.0115],
                },
            ],
            poll: [0.0, -440.0, 130.0],
            nose: [0.0, 0.0, 40.0],
            ear: [[106.0, -430.0, 118.0], [356.0, -474.0, 22.0]],
            muzzle: Muzzle::Mirror([
                ([27.0, -40.0, 66.0], 7.0),
                ([40.0, -39.0, 48.0], 13.5),
                ([49.0, -46.0, 54.0], 8.5),
                ([53.0, -58.0, 63.0], 5.0),
            ]),
            lips: (
                [[0.0, -66.0, -6.0], [0.0, -108.0, -14.0]],
                [3.4, 11.0, 12.5],
            ),
            eye: [50.0, -268.0, 124.0],
            mouth: [0.0, -20.0, -22.0],
            whiskers: ([0.0, -45.0, 5.0], 0.045),
            horn: breed.horns(bull),
            ear_cup: [0.215, 2.05],
            eye_radius: 0.0228,
            deep: 0.52,
            gaze: [0.90, 0.02, 0.43],
            mass: b.mass,
            lean: b.lean,
            ribs: 13,
            locks,
            easy: [0.10, 0.04, -0.06],
            high: [-0.10, -0.06, 0.12],
            graze: [1.32, 0.40, -1.40],
            bow: if name == "calf" { 1.10 } else { 0.90 },
            flag: 0.5,
            gaits: gaits(1.0, 0.94),
            size: b.size,
        };
        if name == "calf" {
            sheet.grow_down();
        }
        Self::cloven(seed, sheet)
    }
}
