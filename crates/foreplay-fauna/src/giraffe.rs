//! The Masai giraffe of the Serengeti: a grown cow.
//!
//! The head is solved from the same marks on photographs (`tools/marks`); the
//! trunk, the neck and the legs are measured on one from the side (iNaturalist,
//! only looked at) and set to the 2.7 m of a cow's withers. How wide the trunk
//! is, seen from the front, is a guess.

use crate::paws::On::{Fore, Hind, Mid, Side};
use crate::paws::{Row, Skull};
use crate::plan::{Gait, Lock, Plan, bone::*, dice};
use crate::stock::{Hoof, Muzzle, Sheet, gaits};
use crate::stock_coat::{Coat, Kind};
use bevy_math::vec3;
use foreplay_eyes::AnimalEye;

/// Millimetres: out, ahead, up. The lips lie at 0 and the brow near -370.
#[rustfmt::skip]
const HEAD_ROWS: &[Row] = &[
    // The long upper lip hangs over the lower one.
    (Mid(HEAD), [0.0, -39.0, -20.0], [0.0, -86.0, 20.0], 24.0, 36.0, 1.26, 12.0),
    (Side(HEAD), [14.5, -42.0, -25.0], [25.5, -92.0, 6.0], 17.0, 28.0, 1.16, 12.0),
    // The loose cheeks behind the corners of the mouth.
    (Side(HEAD), [27.0, -104.0, 14.0], [33.0, -176.0, 36.0], 26.0, 30.0, 1.10, 20.0),
    // The nostril's soft side.
    (Side(HEAD), [20.0, -66.0, 38.0], [23.0, -104.0, 53.0], 17.0, 19.0, 1.26, 10.0),
    // Lower lip and chin.
    (Mid(HEAD), [0.0, -82.0, -36.0], [0.0, -134.0, -13.0], 15.0, 20.0, 1.60, 12.0),
    // The bridge climbs steadily to the brow; the jaw runs straight below it.
    (Mid(HEAD), [0.0, -86.0, 26.0], [0.0, -200.0, 94.0], 36.0, 48.0, 1.06, 14.0),
    (Mid(HEAD), [0.0, -200.0, 94.0], [0.0, -300.0, 146.0], 48.0, 72.0, 0.94, 14.0),
    (Mid(HEAD), [0.0, -118.0, 12.0], [0.0, -260.0, 22.0], 32.0, 48.0, 1.16, 16.0),
    (Mid(HEAD), [0.0, -260.0, 22.0], [0.0, -400.0, 24.0], 48.0, 60.0, 1.05, 16.0),
    // The skull, wide over the eyes, and back to the neck.
    (Mid(HEAD), [0.0, -300.0, 146.0], [0.0, -396.0, 142.0], 72.0, 88.0, 1.04, 14.0),
    (Mid(HEAD), [0.0, -396.0, 142.0], [0.0, -520.0, 116.0], 88.0, 82.0, 1.09, 18.0),
    // The crest at the back of the skull, behind the horns.
    (Mid(HEAD), [0.0, -450.0, 196.0], [0.0, -558.0, 176.0], 44.0, 32.0, 1.30, 18.0),
    // The knob in the middle of the forehead.
    (Mid(HEAD), [0.0, -313.0, 212.0], [0.0, -350.0, 237.0], 29.0, 27.0, 1.25, 16.0),
    // Brow over the eye, cheekbone from under it to the ear.
    (Side(HEAD), [79.0, -340.0, 151.0], [94.0, -404.0, 146.0], 20.0, 23.0, 1.14, 18.0),
    (Side(HEAD), [33.0, -200.0, 64.0], [73.0, -330.0, 84.0], 22.0, 24.0, 1.10, 24.0),
    (Side(HEAD), [73.0, -330.0, 84.0], [91.2, -440.0, 92.0], 24.0, 24.0, 1.14, 22.0),
    // The jaw to its corner.
    (Side(HEAD), [33.0, -270.0, 16.0], [50.2, -410.0, 12.0], 42.0, 54.0, 0.84, 24.0),
    // The muscle that shuts it fills the side from the cheekbone down.
    (Side(HEAD), [42.0, -290.0, 46.0], [66.1, -420.0, 52.0], 34.0, 42.0, 0.91, 30.0),
    // The horns: bone under skin and hair, thick where they start.
    (Side(HEAD), [48.8, -442.0, 186.0], [65.7, -470.0, 238.0], 46.0, 31.0, 0.92, 26.0),
    (Side(HEAD), [65.7, -470.0, 238.0], [73.5, -494.0, 276.0], 30.0, 25.0, 0.94, 14.0),
    (Side(HEAD), [73.5, -494.0, 276.0], [79.0, -511.0, 304.0], 26.0, 29.0, 0.96, 8.0),
    // Root of the ear.
    (Side(HEAD), [84.0, -500.0, 104.0], [108.0, -516.0, 114.0], 26.0, 11.0, 1.10, 30.0),
];

/// The trunk: short, very deep in front, and falling away behind.
#[rustfmt::skip]
const TRUNK: &[Row] = &[
    (Mid(CHEST), [0.0, 2.000, 0.260], [0.0, 1.955, 0.060], 0.485, 0.470, 0.60, 0.08),
    (Mid(LOIN), [0.0, 1.955, 0.060], [0.0, 1.905, -0.220], 0.470, 0.385, 0.74, 0.06),
    (Mid(PELVIS), [0.0, 1.905, -0.220], [0.0, 1.865, -0.420], 0.385, 0.285, 0.82, 0.06),
    (Mid(PELVIS), [0.0, 1.865, -0.420], [0.0, 1.835, -0.570], 0.285, 0.180, 0.92, 0.08),
    // High withers, and the back that runs down from them.
    (Mid(CHEST), [0.0, 2.550, 0.340], [0.0, 2.320, 0.060], 0.125, 0.110, 0.80, 0.18),
    (Mid(LOIN), [0.0, 2.320, 0.060], [0.0, 2.130, -0.340], 0.110, 0.110, 1.20, 0.14),
    (Mid(PELVIS), [0.0, 2.130, -0.340], [0.0, 1.940, -0.620], 0.110, 0.090, 1.40, 0.12),
    // The breast.
    (Mid(CHEST), [0.0, 1.920, 0.590], [0.0, 1.730, 0.500], 0.200, 0.160, 0.84, 0.14),
    // The neck, a long wedge. In short pieces, or a ring shows on the smooth
    // coat wherever one tapers faster than the next.
    (Mid(CHEST), [0.0, 2.250, 0.500], [0.0, 2.362, 0.575], 0.3600, 0.3178, 0.576, 0.16),
    (Mid(CHEST), [0.0, 2.362, 0.575], [0.0, 2.464, 0.658], 0.3178, 0.2806, 0.580, 0.16),
    (Mid(CHEST), [0.0, 2.464, 0.658], [0.0, 2.559, 0.749], 0.2806, 0.2503, 0.592, 0.05),
    (Mid(NECK), [0.0, 2.559, 0.749], [0.0, 2.648, 0.845], 0.2503, 0.2260, 0.612, 0.05),
    (Mid(NECK), [0.0, 2.648, 0.845], [0.0, 2.734, 0.946], 0.2260, 0.2052, 0.635, 0.05),
    (Mid(NECK), [0.0, 2.734, 0.946], [0.0, 2.818, 1.048], 0.2052, 0.1876, 0.656, 0.05),
    (Mid(NECK), [0.0, 2.818, 1.048], [0.0, 2.902, 1.152], 0.1876, 0.1731, 0.679, 0.05),
    (Mid(NECK), [0.0, 2.902, 1.152], [0.0, 2.989, 1.253], 0.1731, 0.1611, 0.703, 0.05),
    (Mid(NECK), [0.0, 2.989, 1.253], [0.0, 3.082, 1.347], 0.1611, 0.1505, 0.728, 0.05),
    (Mid(NECK), [0.0, 3.082, 1.347], [0.0, 3.184, 1.430], 0.1505, 0.1401, 0.753, 0.05),
    (Mid(NAPE), [0.0, 3.184, 1.430], [0.0, 3.296, 1.499], 0.1401, 0.1299, 0.779, 0.05),
    (Mid(NAPE), [0.0, 3.296, 1.499], [0.0, 3.413, 1.562], 0.1299, 0.1201, 0.802, 0.05),
    (Mid(NAPE), [0.0, 3.413, 1.562], [0.0, 3.529, 1.625], 0.1201, 0.1102, 0.824, 0.05),
    (Mid(NAPE), [0.0, 3.529, 1.625], [0.0, 3.640, 1.698], 0.1102, 0.1000, 0.840, 0.05),
    // The throat, where the jaw goes over into the neck.
    (Mid(NAPE), [0.0, 3.360, 1.585], [0.0, 3.500, 1.748], 0.086, 0.065, 0.90, 0.08),
    // The tail.
    (Mid(TAIL), [0.0, 1.900, -0.670], [0.0, 1.760, -0.765], 0.045, 0.032, 1.0, 0.05),
    (Mid(TAIL), [0.0, 1.760, -0.765], [0.0, 1.150, -0.800], 0.030, 0.015, 1.0, 0.03),
    // Shoulder blade, its muscles, the arm.
    (Fore(0), [0.110, 2.400, 0.360], [0.190, 1.930, 0.560], 0.170, 0.155, 0.52, 0.14),
    (Fore(0), [0.160, 2.100, 0.280], [0.195, 1.720, 0.380], 0.160, 0.130, 0.55, 0.14),
    (Fore(1), [0.190, 1.920, 0.570], [0.200, 1.650, 0.420], 0.145, 0.115, 0.72, 0.12),
    // Rump and thigh.
    (Hind(1), [0.110, 1.900, -0.420], [0.185, 1.520, -0.420], 0.230, 0.165, 0.60, 0.14),
    (Hind(1), [0.120, 1.860, -0.560], [0.172, 1.360, -0.550], 0.170, 0.130, 0.66, 0.14),
    (Side(PELVIS), [0.170, 1.640, -0.240], [0.185, 1.480, -0.320], 0.045, 0.045, 0.60, 0.14),
    // The cord above the hock, and tendons behind the cannon bones.
    (Hind(2), [0.180, 1.210, -0.610], [0.168, 0.910, -0.795], 0.036, 0.021, 0.80, 0.060),
    (Hind(3), [0.168, 0.900, -0.795], [0.165, 0.700, -0.758], 0.030, 0.024, 0.85, 0.028),
    (Fore(3), [0.177, 0.760, 0.402], [0.172, 0.260, 0.402], 0.0185, 0.0215, 0.80, 0.016),
    (Hind(3), [0.164, 0.640, -0.744], [0.162, 0.260, -0.718], 0.0185, 0.0215, 0.80, 0.016),
];

const FORELEG: [[f32; 5]; 11] = [
    [0.205, 1.600, 0.400, 0.1150, 0.72],
    [0.200, 1.380, 0.415, 0.0850, 0.78],
    [0.191, 1.150, 0.430, 0.0650, 0.84],
    [0.183, 0.950, 0.446, 0.0610, 0.92],
    [0.180, 0.860, 0.448, 0.0630, 0.94],
    [0.177, 0.740, 0.438, 0.0450, 0.96],
    [0.174, 0.500, 0.436, 0.0395, 1.00],
    [0.172, 0.310, 0.438, 0.0430, 1.03],
    [0.172, 0.205, 0.440, 0.0540, 1.05],
    [0.172, 0.150, 0.465, 0.0470, 1.10],
    [0.172, 0.110, 0.485, 0.0490, 1.12],
];

const HINDLEG: [[f32; 5]; 11] = [
    [0.200, 1.420, -0.430, 0.1350, 0.62],
    [0.190, 1.220, -0.545, 0.1000, 0.66],
    [0.180, 1.040, -0.645, 0.0700, 0.72],
    [0.172, 0.900, -0.715, 0.0600, 0.78],
    [0.168, 0.820, -0.735, 0.0570, 0.80],
    [0.165, 0.680, -0.715, 0.0440, 0.90],
    [0.163, 0.480, -0.700, 0.0395, 0.96],
    [0.162, 0.310, -0.690, 0.0430, 1.00],
    [0.162, 0.205, -0.680, 0.0530, 1.04],
    [0.162, 0.150, -0.655, 0.0465, 1.10],
    [0.162, 0.110, -0.635, 0.0480, 1.12],
];

const TASSEL: u64 = 700;
const MANE: u64 = 15000;
const TUFTS: u64 = 4200;

/// Whether this lock stands in the rust-red mane; the others are black.
pub(crate) fn mane(id: u64) -> bool {
    (TASSEL..TASSEL + MANE).contains(&id)
}

fn hair(seed: u64, skull: &Skull) -> Vec<Lock> {
    let own = |k: u64| dice(seed + 11, k);
    let mut all = Vec::new();
    for i in 0..TASSEL {
        // Black and long, from two thirds down the tail.
        let (a, t) = (own(i) * std::f32::consts::TAU, own(1000 + i));
        all.push(Lock {
            bone: TAIL,
            root: vec3(
                a.cos() * 0.014,
                1.400 - 0.250 * t,
                -0.787 - 0.014 * t + a.sin() * 0.012,
            ),
            way: vec3(a.cos() * 0.26, -1.0, a.sin() * 0.26),
            long: 0.24 + 0.34 * own(2000 + i),
            wide: 0.008,
        });
    }
    // The ridge of the neck from the poll to the withers: up, ahead.
    let poll = skull.at([0.0, -585.0, 160.0]);
    let ridge = [
        [poll[1], poll[2]],
        [3.570, 1.522],
        [3.258, 1.308],
        [2.985, 0.985],
        [2.740, 0.600],
        [2.660, 0.390],
    ];
    let last = ridge.len() - 1;
    for i in 0..MANE {
        let t = (own(100_000 + i) * last as f32).min(last as f32 - 1e-3);
        let (k, f) = (t as usize, t.fract());
        let at = |n: usize| ridge[k][n] + (ridge[k + 1][n] - ridge[k][n]) * f;
        // It stands straight out of the ridge, a hand's width high.
        let (dy, dz) = (ridge[k][0] - ridge[k + 1][0], ridge[k][1] - ridge[k + 1][1]);
        let long = dy.hypot(dz);
        let out = vec3(0.0, dz / long, -dy / long);
        let x = (own(110_000 + i) - 0.5) * 0.034;
        let low = 1.0 - 0.55 * (t / last as f32).powi(3);
        let stray = |n: u64| own(n * 10_000 + 120_000 + i) - 0.5;
        all.push(Lock {
            bone: match t {
                t if t < 2.0 => NAPE,
                t if t < 3.9 => NECK,
                _ => CHEST,
            },
            root: vec3(x, at(0), at(1)) - out * 0.022,
            way: out
                + vec3(
                    x * 7.0 + 0.22 * stray(0),
                    0.30 * stray(1) - 0.12,
                    0.30 * stray(2),
                ),
            long: (0.080 + 0.045 * own(150_000 + i)) * low,
            wide: 0.0024,
        });
    }
    for i in 0..TUFTS {
        // A ring of black hair round the end of each horn.
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        let (a, t) = (own(60_000 + i) * std::f32::consts::TAU, own(62_000 + i));
        let r = 22.0 + 5.0 * t;
        let root = skull.at([
            side * (75.0 + 4.0 * t + r * a.cos()),
            -496.0 - 14.0 * t + r * a.sin(),
            270.0 + 42.0 * t,
        ]);
        let (up, back) = (0.95, -0.42);
        all.push(Lock {
            bone: HEAD,
            root: root.into(),
            way: vec3(
                side * (0.10 + 0.38 * a.cos()),
                up + 0.3 * (own(64_000 + i) - 0.5),
                back + 0.36 * a.sin(),
            ),
            long: 0.007 + 0.009 * own(66_000 + i),
            wide: 0.0024,
        });
    }
    all
}

/// It walks with both legs of a side close after each other, and from about
/// 3 m/s it gallops: it has no trot. How far the forefeet land after the hind
/// ones in the gallop is a guess.
fn goes() -> Vec<Gait> {
    let all = gaits(1.0, 1.0);
    vec![
        Gait {
            lands: [0.14, 0.64, 0.0, 0.5],
            duty: 0.70,
            ..all[0]
        },
        Gait {
            from: 0.56,
            lands: [0.42, 0.73, 0.19, 0.0],
            duty: 0.40,
            rock: [0.050, 1.0, 0.10],
            arch: [0.02, 0.93],
            ..all[3]
        },
    ]
}

pub(crate) fn skull() -> Skull {
    Skull {
        rows: HEAD_ROWS,
        // From the lips to the back of the skull 0.26 of the height at the
        // withers, as on four photographs from the side. With `size` that
        // makes a skull of 61 cm; a Masai cow's is 56 (FMNH 127880, figure
        // 7 of https://doi.org/10.1371/journal.pone.0315043), a northern
        // bull's 62 (MNHNL 132557).
        big: 0.00119,
        tip: [-20.0, -7.0],
        nose: [3.454, 2.233],
        lean: 0.21,
    }
}

impl Plan {
    /// A cow of the Masai giraffe.
    pub fn giraffe(seed: u64) -> Self {
        let skull = skull();
        let sheet = Sheet {
            name: "giraffe",
            sight: AnimalEye::Elk,
            coat: Coat {
                kind: Kind::Giraffe,
                bull: false,
                poll: [-540.0, 130.0],
                nose: [-20.0, -7.0],
            },
            spine: [
                [0.0, 2.080, -0.200],
                [0.0, 2.200, 0.120],
                [0.0, 2.420, 0.620],
                [0.0, 3.120, 1.360],
            ],
            rump: [0.0, 1.930, -0.560],
            tail: [[0.0, 1.900, -0.700], [0.0, 1.150, -0.800]],
            fore: [
                [0.070, 2.520, 0.280],
                [0.190, 1.920, 0.620],
                [0.200, 1.610, 0.370],
                [0.182, 0.900, 0.450],
                [0.172, 0.200, 0.440],
                [0.172, 0.000, 0.560],
            ],
            hind: [
                [0.120, 1.860, -0.500],
                [0.200, 1.420, -0.400],
                [0.170, 0.860, -0.740],
                [0.162, 0.200, -0.680],
                [0.162, 0.000, -0.550],
            ],
            flesh: TRUNK.to_vec(),
            lines: [FORELEG.to_vec(), HINDLEG.to_vec()],
            joints: [[3.6, 8.0]; 2],
            // It has no dewclaws: they lie inside the pastern.
            hooves: [
                Hoof {
                    half: 0.046,
                    long: 0.215,
                    high: 0.125,
                    apart: 0.092,
                    dew: [0.150, 0.095, 0.012],
                },
                Hoof {
                    half: 0.044,
                    long: 0.205,
                    high: 0.120,
                    apart: 0.088,
                    dew: [0.150, 0.095, 0.012],
                },
            ],
            poll: [0.0, -540.0, 130.0],
            nose: [0.0, -20.0, -7.0],
            ear: [[112.0, -506.0, 112.0], [256.0, -550.0, 208.0]],
            // A slit that it can close, high on the side of the muzzle.
            muzzle: Muzzle::Mirror([
                ([21.0, -57.0, 27.0], 4.0),
                ([26.5, -68.0, 42.0], 6.0),
                ([29.0, -80.0, 54.0], 6.5),
                ([30.0, -95.0, 63.0], 4.5),
            ]),
            lips: ([[0.0, -84.0, -40.0], [0.0, -150.0, -10.0]], [1.8, 6.0, 7.0]),
            eye: [40.0, -370.0, 116.0],
            mouth: [0.0, -40.0, -36.0],
            whiskers: ([0.0, -60.0, -10.0], 0.030),
            horn: Vec::new(),
            ear_cup: [0.30, 1.50],
            eye_radius: 0.0268,
            deep: 0.68,
            gaze: [0.93, 0.02, 0.34],
            // Cows weigh 25.4 L G^2 + 66 kg (Hall-Martin 1977, metres): 740
            // with this one's length and girth, once it has its `size`.
            mass: 1000.0,
            lean: 0.12,
            ribs: 14,
            locks: hair(seed, &skull),
            skull,
            easy: [0.05, 0.03, 0.0],
            high: [-0.20, -0.10, 0.16],
            graze: [1.55, 0.45, -0.90],
            bow: 2.60,
            flag: 0.8,
            gaits: goes(),
            size: 0.90,
        };
        Self::cloven(seed, sheet)
    }
}
