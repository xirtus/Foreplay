//! The wildebeest, a blue one of the white-bearded kind that crosses the
//! Serengeti.
//!
//! High in front and light behind, on thin legs, with a long straight face that
//! hangs almost upright. The head is solved from the same marks on eight
//! photographs, the trunk measured on one from the side (iNaturalist, only
//! looked at).

use crate::paws::On::{Fore, Hind, Mid, Side};
use crate::paws::{Row, Skull};
use crate::plan::{Lock, Plan, bone::*, dice};
use crate::stock::{Hoof, Muzzle, Sheet, gaits};
use crate::stock_coat::{Coat, Kind};
use bevy_math::vec3;
use foreplay_eyes::AnimalEye;

/// Millimetres: out, ahead of the front teeth, up from their line.
#[rustfmt::skip]
const HEAD_ROWS: &[Row] = &[
    // The muzzle: broad, square and blunt, with great flaps over the nostrils.
    (Mid(HEAD), [0.0, -66.0, 28.0], [0.0, -34.0, 26.0], 37.0, 34.0, 1.60, 14.0),
    (Side(HEAD), [50.0, -62.0, 40.0], [48.0, -30.0, 33.0], 30.0, 27.0, 1.0, 18.0),
    (Side(HEAD), [44.0, -74.0, 10.0], [41.0, -28.0, 8.0], 26.0, 22.0, 1.0, 20.0),
    // Lower lip and chin.
    (Mid(HEAD), [0.0, -98.0, -28.0], [0.0, -40.0, -26.0], 27.0, 24.0, 1.80, 16.0),
    // The long straight bridge, narrow behind the muzzle, and the jaw under it.
    (Mid(HEAD), [0.0, -72.0, 28.0], [0.0, -300.0, 94.0], 34.0, 56.0, 1.20, 30.0),
    (Mid(HEAD), [0.0, -210.0, 72.0], [0.0, -420.0, 130.0], 48.0, 56.0, 1.26, 30.0),
    (Mid(HEAD), [0.0, -96.0, 2.0], [0.0, -330.0, 24.0], 38.0, 72.0, 1.06, 28.0),
    // Forehead and the block of bone the horns stand on.
    (Mid(HEAD), [0.0, -330.0, 126.0], [0.0, -452.0, 156.0], 50.0, 50.0, 1.42, 30.0),
    (Side(HEAD), [22.0, -450.0, 160.0], [28.0, -480.0, 156.0], 44.0, 40.0, 1.0, 26.0),
    // Over the eye, and the cheekbone that runs back from under it.
    (Side(HEAD), [60.0, -300.0, 148.0], [72.0, -372.0, 162.0], 17.0, 19.0, 1.0, 24.0),
    (Side(HEAD), [54.0, -200.0, 64.0], [77.0, -345.0, 102.0], 14.0, 18.0, 1.0, 40.0),
    (Side(HEAD), [79.0, -345.0, 104.0], [79.0, -450.0, 106.0], 16.0, 18.0, 1.0, 28.0),
    // The chewing muscle, and the jaw to its corner.
    (Side(HEAD), [40.0, -330.0, 14.0], [46.0, -425.0, 20.0], 56.0, 54.0, 0.70, 36.0),
    (Side(HEAD), [34.0, -250.0, -26.0], [46.0, -405.0, -34.0], 22.0, 32.0, 0.8, 34.0),
    (Side(HEAD), [42.0, -118.0, 4.0], [50.0, -240.0, 14.0], 20.0, 23.0, 1.0, 28.0),
    // Root of the ear.
    (Side(HEAD), [80.0, -450.0, 72.0], [100.0, -458.0, 50.0], 23.0, 17.0, 1.0, 30.0),
];

/// The trunk, from the shoulder of 1.36 m back to light hips.
#[rustfmt::skip]
const TRUNK: &[Row] = &[
    (Mid(CHEST), [0.000, 0.965, 0.420], [0.000, 0.960, 0.150], 0.330, 0.308, 0.49, 0.030),
    (Mid(LOIN), [0.000, 0.960, 0.150], [0.000, 0.920, -0.080], 0.302, 0.257, 0.63, 0.018),
    (Mid(LOIN), [0.000, 0.920, -0.080], [0.000, 0.975, -0.310], 0.257, 0.145, 0.86, 0.018),
    (Mid(PELVIS), [0.000, 0.975, -0.310], [0.000, 0.990, -0.470], 0.148, 0.142, 0.86, 0.024),
    (Mid(PELVIS), [0.000, 0.985, -0.470], [0.000, 1.000, -0.550], 0.148, 0.095, 0.86, 0.030),
    // The withers, and the back that falls from them to the tail.
    (Mid(CHEST), [0.000, 1.240, 0.400], [0.000, 1.190, 0.190], 0.110, 0.090, 0.55, 0.070),
    (Mid(LOIN), [0.000, 1.190, 0.190], [0.000, 1.118, -0.290], 0.088, 0.065, 1.14, 0.060),
    (Mid(PELVIS), [0.000, 1.118, -0.290], [0.000, 1.075, -0.520], 0.066, 0.050, 1.32, 0.048),
    // Hip bones and pins.
    (Side(PELVIS), [0.100, 1.104, -0.310], [0.130, 1.076, -0.340], 0.040, 0.034, 1.0, 0.10),
    (Side(PELVIS), [0.066, 1.030, -0.550], [0.068, 1.000, -0.572], 0.042, 0.036, 1.0, 0.06),
    // The breast between the shoulders.
    (Mid(CHEST), [0.000, 0.860, 0.560], [0.000, 0.730, 0.420], 0.135, 0.100, 0.79, 0.050),
    // The neck: deep, flat, and held level.
    (Mid(CHEST), [0.000, 1.050, 0.440], [0.000, 1.075, 0.620], 0.270, 0.225, 0.44, 0.060),
    (Mid(NECK), [0.000, 1.075, 0.620], [0.000, 1.135, 0.760], 0.225, 0.172, 0.45, 0.030),
    (Mid(NAPE), [0.0, 1.135, 0.760], [0.0, 1.215, 0.850], 0.172, 0.108, 0.60, 0.05),
    // The tail.
    (Mid(TAIL), [0.0, 1.092, -0.525], [0.0, 1.035, -0.600], 0.030, 0.025, 1.0, 0.04),
    (Mid(TAIL), [0.0, 1.035, -0.600], [0.0, 0.640, -0.630], 0.023, 0.010, 1.0, 0.02),
    // Shoulder blade, its muscles, the arm.
    (Fore(0), [0.085, 1.180, 0.300], [0.150, 0.930, 0.500], 0.104, 0.101, 0.50, 0.060),
    (Fore(0), [0.125, 1.040, 0.250], [0.148, 0.830, 0.360], 0.103, 0.093, 0.52, 0.055),
    (Fore(1), [0.150, 0.920, 0.510], [0.146, 0.745, 0.405], 0.096, 0.084, 0.72, 0.10),
    // Rump and thigh.
    (Hind(1), [0.090, 0.995, -0.380], [0.142, 0.805, -0.360], 0.120, 0.084, 0.63, 0.048),
    (Hind(1), [0.088, 0.985, -0.485], [0.128, 0.735, -0.475], 0.101, 0.078, 0.66, 0.066),
    (Side(PELVIS), [0.140, 0.880, -0.270], [0.152, 0.780, -0.325], 0.026, 0.026, 0.6, 0.10),
    // The cord above the hock, and tendons behind the cannon bones.
    (Hind(2), [0.132, 0.660, -0.500], [0.124, 0.520, -0.592], 0.018, 0.017, 0.8, 0.030),
    (Hind(3), [0.124, 0.510, -0.590], [0.124, 0.390, -0.560], 0.022, 0.019, 0.85, 0.020),
    (Fore(3), [0.128, 0.330, 0.374], [0.126, 0.150, 0.372], 0.014, 0.017, 0.8, 0.012),
    (Hind(3), [0.124, 0.370, -0.556], [0.124, 0.160, -0.532], 0.014, 0.017, 0.8, 0.012),
];

/// The legs from the elbow and the stifle down.
const FORELEG: [[f32; 5]; 11] = [
    [0.150, 0.770, 0.372, 0.092, 0.70],
    [0.146, 0.660, 0.380, 0.062, 0.78],
    [0.139, 0.545, 0.394, 0.041, 0.84],
    [0.132, 0.430, 0.404, 0.036, 0.92],
    [0.130, 0.375, 0.406, 0.037, 0.94],
    [0.128, 0.310, 0.396, 0.025, 0.96],
    [0.127, 0.225, 0.392, 0.023, 1.00],
    [0.126, 0.170, 0.390, 0.026, 1.04],
    [0.126, 0.130, 0.388, 0.031, 1.06],
    [0.126, 0.098, 0.408, 0.027, 1.12],
    [0.126, 0.074, 0.424, 0.028, 1.16],
];

const HINDLEG: [[f32; 5]; 11] = [
    [0.155, 0.770, -0.330, 0.090, 0.64],
    [0.146, 0.680, -0.415, 0.080, 0.64],
    [0.137, 0.595, -0.490, 0.050, 0.70],
    [0.129, 0.520, -0.548, 0.037, 0.78],
    [0.126, 0.455, -0.558, 0.035, 0.80],
    [0.125, 0.370, -0.545, 0.025, 0.90],
    [0.124, 0.265, -0.530, 0.023, 0.96],
    [0.124, 0.180, -0.520, 0.026, 1.02],
    [0.124, 0.136, -0.516, 0.031, 1.04],
    [0.124, 0.102, -0.494, 0.027, 1.12],
    [0.124, 0.076, -0.476, 0.028, 1.16],
];

/// How many locks its tail and its mane have; the beard comes after them.
const TAIL_HAIR: u64 = 420;
const MANE: u64 = 1500;
/// The locks of the pale beard on the chin; behind them a dark fringe hangs from the throat.
const CHIN: u64 = 620;
const THROAT: u64 = 300;

/// How far back under the jaw a lock of the beard grows, 0 at the chin and 1
/// where it ends.
pub(crate) fn beard(id: u64) -> Option<f32> {
    (TAIL_HAIR + MANE..TAIL_HAIR + MANE + CHIN)
        .contains(&id)
        .then(|| (id - TAIL_HAIR - MANE) as f32 / CHIN as f32)
}

fn hair(seed: u64, skull: &Skull) -> Vec<Lock> {
    let own = |k: u64| dice(seed + 11, k);
    let mut all = Vec::new();
    for i in 0..TAIL_HAIR {
        // Like a horse's, from half way down almost to the ground.
        let (a, t) = (own(i) * std::f32::consts::TAU, own(500 + i));
        all.push(Lock {
            bone: TAIL,
            root: vec3(
                a.cos() * 0.014,
                0.970 - 0.340 * t,
                -0.606 - 0.022 * t + a.sin() * 0.012,
            ),
            way: vec3(a.cos() * 0.34, -1.0, a.sin() * 0.34 - 0.08),
            long: 0.22 + 0.30 * own(1000 + i),
            wide: 0.008,
        });
    }
    // The ridge the mane stands on: height and place, from the poll to behind the withers.
    let poll = skull.at([0.0, -500.0, 172.0]);
    let ridge = [
        [poll[1], poll[2] - 0.01],
        [1.318, 0.800],
        [1.300, 0.700],
        [1.312, 0.600],
        [1.338, 0.500],
        [1.350, 0.400],
        [1.325, 0.300],
        [1.292, 0.200],
    ];
    for i in 0..MANE {
        let t = own(2000 + i) * (ridge.len() - 1) as f32;
        let (k, f) = (t as usize, t.fract());
        let at = |n: usize| ridge[k][n] + (ridge[k + 1][n] - ridge[k][n]) * f;
        let x = (own(4000 + i) - 0.5) * 0.036;
        let side = if own(6000 + i) < 0.72 { 1.0 } else { -1.0 };
        // Short and upright on the withers, long and falling over on the neck.
        let u = t / (ridge.len() - 1) as f32;
        let long = 0.150 + 0.300 * (1.0 - (2.0 * u - 0.9).powi(2)).max(0.0);
        // Not down onto the shoulders: they move under it, and would swallow
        // the middle of a lock and show its tip.
        let long = long.min(0.20 + 0.90 * (at(1) - 0.45).max(0.0));
        let bone = match at(1) {
            z if z > 0.77 => NAPE,
            z if z > 0.60 => NECK,
            _ => CHEST,
        };
        all.push(Lock {
            bone,
            root: vec3(x, at(0) - 0.014, at(1)),
            way: vec3(
                side * (0.7 + 0.5 * own(8000 + i)),
                0.55 - 0.5 * own(9000 + i),
                -0.75,
            ),
            long: long * (0.55 + 0.6 * own(10_000 + i)),
            wide: 0.007,
        });
    }
    for i in 0..CHIN + THROAT {
        // The beard: from the chin along the jaw and down the throat.
        let x = own(12_000 + i) * 2.0 - 1.0;
        let back = i as f32 / CHIN as f32;
        let chin = i < CHIN;
        let (bone, root) = if chin {
            let p = [
                x.signum() * x.abs().powf(1.0 - 0.75 * back) * (56.0 + 6.0 * back),
                -46.0 - 260.0 * back,
                -44.0 + 26.0 * back,
            ];
            (HEAD, skull.at(p))
        } else {
            let down = (i - CHIN) as f32 / THROAT as f32;
            (
                NAPE,
                [x * 0.020, 1.075 - 0.200 * down, 0.850 - 0.170 * down],
            )
        };
        all.push(Lock {
            bone,
            root: root.into(),
            way: vec3(
                0.85 * x + 0.55 * (own(16_000 + i) - 0.5),
                -1.0,
                -0.10 + 0.40 * (own(18_000 + i) - 0.5),
            ),
            // Longest under the chin, with single locks that hang out of it.
            long: (0.04 + 0.14 * own(20_000 + i).powf(1.4))
                * if chin { 1.15 - 0.45 * back } else { 0.95 },
            wide: 0.0030,
        });
    }
    all
}

impl Plan {
    /// A wildebeest bull.
    pub fn wildebeest(seed: u64) -> Self {
        let skull = Skull {
            rows: HEAD_ROWS,
            big: 0.00100,
            tip: [16.0, 40.0],
            nose: [0.885, 1.080],
            lean: 0.90,
        };
        let sheet = Sheet {
            name: "wildebeest",
            sight: AnimalEye::Cow,
            coat: Coat {
                kind: Kind::Gnu,
                bull: true,
                poll: [-481.0, 170.0],
                nose: [0.0, 34.0],
            },
            spine: [
                [0.0, 1.080, -0.295],
                [0.0, 1.125, 0.060],
                [0.0, 1.110, 0.520],
                [0.0, 1.200, 0.740],
            ],
            rump: [0.0, 1.055, -0.525],
            tail: [[0.0, 1.092, -0.555], [0.0, 0.640, -0.630]],
            fore: [
                [0.060, 1.290, 0.260],
                [0.150, 0.900, 0.530],
                [0.152, 0.760, 0.365],
                [0.130, 0.385, 0.404],
                [0.126, 0.134, 0.388],
                [0.126, 0.000, 0.490],
            ],
            hind: [
                [0.095, 0.980, -0.410],
                [0.155, 0.770, -0.290],
                [0.126, 0.490, -0.566],
                [0.124, 0.140, -0.516],
                [0.124, 0.000, -0.414],
            ],
            flesh: TRUNK.to_vec(),
            lines: [FORELEG.to_vec(), HINDLEG.to_vec()],
            joints: [[3.6, 8.0]; 2],
            hooves: [
                Hoof {
                    half: 0.024,
                    long: 0.108,
                    high: 0.066,
                    apart: 0.048,
                    dew: [0.100, 0.118, 0.010],
                },
                Hoof {
                    half: 0.022,
                    long: 0.104,
                    high: 0.064,
                    apart: 0.045,
                    dew: [0.102, 0.118, 0.010],
                },
            ],
            poll: [0.0, -481.0, 170.0],
            nose: [0.0, 0.0, 34.0],
            ear: [[96.0, -458.0, 62.0], [277.0, -501.0, 48.0]],
            muzzle: Muzzle::Mirror([
                ([30.0, -42.0, 54.0], 7.0),
                ([46.0, -40.0, 38.0], 13.0),
                ([58.0, -48.0, 40.0], 10.0),
                ([60.0, -64.0, 50.0], 5.0),
            ]),
            lips: (
                [[0.0, -66.0, -6.0], [0.0, -112.0, -12.0]],
                [3.0, 10.0, 11.0],
            ),
            eye: [30.0, -339.0, 140.0],
            mouth: [0.0, -20.0, -22.0],
            whiskers: ([0.0, -45.0, 5.0], 0.045),
            // Out and a little down from the brow, then up, and in at the tips.
            horn: vec![
                ([22.0, -468.0, 176.0], 25.0),
                ([42.0, -476.0, 200.0], 34.0),
                ([72.0, -482.0, 190.0], 38.0),
                ([126.0, -492.0, 154.0], 35.0),
                ([188.0, -506.0, 124.0], 28.0),
                ([242.0, -532.0, 134.0], 24.0),
                ([276.0, -568.0, 164.0], 19.0),
                ([268.0, -606.0, 192.0], 14.0),
                ([228.0, -636.0, 206.0], 9.0),
                ([176.0, -658.0, 210.0], 2.5),
            ],
            ear_cup: [0.23, 1.50],
            eye_radius: 0.0205,
            deep: 0.62,
            gaze: [0.93, 0.04, 0.36],
            mass: 230.0,
            lean: 0.42,
            ribs: 14,
            locks: hair(seed, &skull),
            skull,
            easy: [0.05, 0.03, 0.0],
            high: [-0.16, -0.10, 0.16],
            graze: [1.17, 0.42, -1.32],
            bow: 2.60,
            flag: 0.6,
            gaits: gaits(1.0, 0.94),
            size: 1.0,
        };
        Self::cloven(seed, sheet)
    }
}
