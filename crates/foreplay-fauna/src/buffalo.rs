//! The two buffaloes: the American bison and the African buffalo.
//!
//! Both have the skull of an ox, broadened from the eyes back and put low. The
//! bison is all shoulder: a hump of 1.75 m on long spines, wool in front,
//! light hips behind. The African one is a barrel on short legs under a
//! helmet of horn.

use crate::cattle::{Build, FORELEG, HINDLEG, body};
use crate::coat::smooth;
use crate::paws::On::{self, Fore, Hind, Mid, Side};
use crate::paws::{Row, Skull};
use crate::plan::{Lock, Plan, bone::*, dice};
use crate::stock::{Hoof, Muzzle, Sheet, gaits};
use crate::stock_coat::{Coat, Kind};
use bevy_math::vec3;
use foreplay_eyes::AnimalEye;

/// A narrower muzzle and brow than a dairy cow. Millimetres: out, ahead of the front teeth, up from their line.
#[rustfmt::skip]
const HEAD_ROWS: &[Row] = &[
    // The muzzle: a broad blunt box.
    (Mid(HEAD), [0.0, -62.0, 40.0], [0.0, -29.0, 37.0], 45.0, 42.0, 1.40, 14.0),
    (Side(HEAD), [34.0, -44.0, 52.0], [31.0, -20.0, 48.0], 27.0, 25.0, 1.0, 16.0),
    (Side(HEAD), [36.0, -66.0, 14.0], [32.0, -20.0, 14.0], 26.0, 22.0, 1.0, 18.0),
    // Lower lip and chin.
    (Mid(HEAD), [0.0, -90.0, -30.0], [0.0, -48.0, -30.0], 31.0, 26.0, 1.55, 14.0),
    // The bridge of the nose and the jaw under it.
    (Mid(HEAD), [0.0, -62.0, 48.0], [0.0, -265.0, 92.0], 46.0, 70.0, 1.04, 26.0),
    (Mid(HEAD), [0.0, -90.0, 6.0], [0.0, -290.0, 18.0], 50.0, 88.0, 0.88, 26.0),
    // Forehead, broad and flat, and the poll.
    (Mid(HEAD), [0.0, -265.0, 92.0], [0.0, -430.0, 118.0], 70.0, 74.0, 1.28, 30.0),
    (Side(HEAD), [42.0, -275.0, 120.0], [52.0, -430.0, 142.0], 38.0, 46.0, 1.0, 34.0),
    (Side(HEAD), [22.0, -440.0, 150.0], [26.0, -462.0, 146.0], 50.0, 46.0, 1.0, 30.0),
    // Over the eye, and the cheekbone that runs back from under it.
    (Side(HEAD), [78.0, -252.0, 144.0], [92.0, -318.0, 156.0], 19.0, 21.0, 1.0, 26.0),
    (Side(HEAD), [62.0, -190.0, 66.0], [88.0, -300.0, 88.0], 12.0, 17.0, 1.0, 44.0),
    (Side(HEAD), [92.0, -300.0, 92.0], [92.0, -400.0, 100.0], 17.0, 18.0, 1.0, 30.0),
    // The great chewing muscle, and the jaw to its corner.
    (Side(HEAD), [44.0, -300.0, 6.0], [50.0, -385.0, 6.0], 66.0, 62.0, 0.72, 36.0),
    (Side(HEAD), [36.0, -230.0, -38.0], [50.0, -370.0, -46.0], 26.0, 38.0, 0.8, 34.0),
    // Cheek muscle behind the corner of the mouth.
    (Side(HEAD), [44.0, -110.0, 2.0], [54.0, -220.0, 12.0], 22.0, 26.0, 1.0, 26.0),
    // Root of the ear.
    (Side(HEAD), [84.0, -428.0, 120.0], [106.0, -434.0, 114.0], 27.0, 20.0, 1.0, 34.0),
];

/// That head, `wide` times as broad from the eyes back.
fn head(wide: f32) -> Vec<Row> {
    let k = |z: f32| 1.0 + (wide - 1.0) * ((-90.0 - z) / 150.0).clamp(0.0, 1.0);
    HEAD_ROWS
        .iter()
        .map(|&(on, a, b, ra, rb, w, soft)| {
            let out = |p: [f32; 3]| [p[0] * k(p[1]), p[1], p[2]];
            let w = if matches!(on, On::Mid(_)) {
                w * k(0.5 * (a[1] + b[1]))
            } else {
                w
            };
            (on, out(a), out(b), ra, rb, w, soft)
        })
        .collect()
}

/// The nostrils of a broad muzzle, each a comma.
const BROAD: Muzzle = Muzzle::Mirror([
    ([28.0, -38.0, 66.0], 6.0),
    ([40.0, -37.0, 50.0], 13.0),
    ([49.0, -43.0, 54.0], 8.5),
    ([54.0, -54.0, 61.0], 4.5),
]);

/// The hoof stays as it is; the leg above it is `high` times as long.
fn leg(y: f32, high: f32) -> f32 {
    if y < 0.16 {
        y
    } else {
        0.16 + (y - 0.16) * high
    }
}

/// The trunk of a bison bull.
#[rustfmt::skip]
fn bison() -> Vec<Row> {
    vec![
        // Deep in front, tucked up and narrow behind.
        (Mid(CHEST), [0.0, 1.050, 0.440], [0.0, 1.030, 0.120], 0.440, 0.425, 0.70, 0.06),
        (Mid(LOIN), [0.0, 1.030, 0.120], [0.0, 1.000, -0.300], 0.425, 0.375, 0.80, 0.03),
        (Mid(PELVIS), [0.0, 1.000, -0.300], [0.0, 1.050, -0.600], 0.375, 0.285, 0.82, 0.03),
        (Mid(PELVIS), [0.0, 1.050, -0.600], [0.0, 1.150, -0.850], 0.285, 0.175, 0.86, 0.05),
        // The hump, and the line of the back that falls from it to the tail.
        (Mid(CHEST), [0.0, 1.545, 0.620], [0.0, 1.520, 0.400], 0.250, 0.235, 0.66, 0.20),
        (Mid(LOIN), [0.0, 1.490, 0.330], [0.0, 1.352, -0.060], 0.215, 0.168, 0.90, 0.18),
        (Mid(LOIN), [0.0, 1.352, -0.060], [0.0, 1.294, -0.300], 0.168, 0.140, 0.95, 0.15),
        (Mid(PELVIS), [0.0, 1.294, -0.300], [0.0, 1.296, -0.520], 0.140, 0.115, 1.10, 0.12),
        (Mid(PELVIS), [0.0, 1.296, -0.520], [0.0, 1.320, -0.780], 0.115, 0.085, 1.20, 0.12),
        (Mid(CHEST), [0.0, 1.460, 0.680], [0.0, 1.310, 0.880], 0.250, 0.235, 0.80, 0.14),
        // Hip bones and pins under round flesh.
        (Side(PELVIS), [0.140, 1.250, -0.500], [0.190, 1.225, -0.530], 0.070, 0.060, 1.0, 0.12),
        (Side(PELVIS), [0.080, 1.160, -0.850], [0.085, 1.120, -0.885], 0.070, 0.060, 1.0, 0.09),
        // The neck hangs low, thick with wool.
        (Mid(CHEST), [0.0, 1.095, 0.550], [0.0, 1.155, 0.760], 0.375, 0.305, 0.80, 0.12),
        (Mid(NECK), [0.0, 1.155, 0.760], [0.0, 1.175, 0.930], 0.312, 0.268, 0.92, 0.06),
        (Mid(NAPE), [0.0, 1.175, 0.930], [0.0, 1.205, 1.030], 0.268, 0.232, 0.98, 0.06),
        // The apron of wool from the throat to between the legs.
        (Mid(NECK), [0.0, 0.935, 0.830], [0.0, 0.760, 0.690], 0.095, 0.130, 0.72, 0.12),
        (Mid(CHEST), [0.0, 0.760, 0.690], [0.0, 0.680, 0.440], 0.130, 0.130, 0.90, 0.12),
        // A short tail.
        (Mid(TAIL), [0.0, 1.325, -0.820], [0.0, 1.200, -0.945], 0.034, 0.027, 1.0, 0.05),
        (Mid(TAIL), [0.0, 1.200, -0.945], [0.0, 0.840, -0.985], 0.025, 0.012, 1.0, 0.02),
        // Shoulder and arm.
        (Fore(0), [0.110, 1.300, 0.350], [0.215, 1.000, 0.540], 0.170, 0.150, 0.56, 0.16),
        (Fore(0), [0.160, 1.120, 0.250], [0.200, 0.870, 0.380], 0.150, 0.130, 0.60, 0.14),
        (Fore(1), [0.205, 0.980, 0.560], [0.190, 0.790, 0.440], 0.125, 0.115, 0.78, 0.12),
        // Pantaloons of long hair down to the knee.
        (Fore(2), [0.178, 0.760, 0.430], [0.164, 0.500, 0.446], 0.165, 0.108, 0.88, 0.10),
        (Fore(3), [0.158, 0.480, 0.446], [0.149, 0.190, 0.430], 0.100, 0.058, 0.92, 0.06),
        // Thigh, smaller than the shoulder.
        (Hind(1), [0.110, 1.080, -0.580], [0.180, 0.850, -0.460], 0.190, 0.145, 0.66, 0.12),
        (Hind(1), [0.110, 1.060, -0.740], [0.155, 0.760, -0.680], 0.150, 0.118, 0.74, 0.13),
        (Side(PELVIS), [0.200, 0.840, -0.330], [0.196, 0.750, -0.420], 0.045, 0.045, 0.6, 0.12),
        (Hind(2), [0.160, 0.700, -0.720], [0.150, 0.550, -0.842], 0.024, 0.022, 0.8, 0.040),
        (Hind(3), [0.150, 0.540, -0.840], [0.150, 0.420, -0.800], 0.030, 0.026, 0.85, 0.025),
        (Fore(3), [0.150, 0.370, 0.424], [0.148, 0.170, 0.420], 0.020, 0.024, 0.8, 0.014),
        (Hind(3), [0.150, 0.410, -0.796], [0.150, 0.180, -0.768], 0.020, 0.024, 0.8, 0.014),
    ]
}

/// The cow's trunk made heavy, with the neck carried lower.
fn barrel() -> Vec<Row> {
    let build = Build {
        stout: 1.26,
        meat: 1.65,
        neck: 1.40,
        crest: 0.45,
        udder: 0.0,
        dewlap: 0.40,
        leg: 1.24,
        lean: 0.40,
        mass: 0.0,
        size: 0.0,
    };
    let mut all = body(&build);
    for (_, a, b, ..) in &mut all {
        for p in [a, b] {
            p[1] = leg(p[1], 0.965) - 0.030 * low(p[2]);
            // The rump falls away to the tail.
            p[1] -= 0.060 * smooth(-0.55, -0.80, p[2]) * smooth(1.10, 1.22, p[1]);
            // Less of a brisket than a cow has, and a shorter rump.
            p[2] -= 0.10 * smooth(1.05, 0.80, p[1]) * smooth(0.48, 0.62, p[2])
                - 0.05 * smooth(-0.68, -0.80, p[2]);
        }
    }
    all.extend([
        // A deep chest and belly, and a throat as deep as the head is long.
        (
            Mid(CHEST),
            [0.0, 0.880, 0.480],
            [0.0, 0.840, 0.150],
            0.250,
            0.290,
            1.08,
            0.12,
        ),
        (
            Mid(LOIN),
            [0.0, 0.840, 0.150],
            [0.0, 0.905, -0.280],
            0.290,
            0.250,
            1.18,
            0.12,
        ),
        (
            Mid(CHEST),
            [0.0, 0.990, 0.520],
            [0.0, 1.090, 0.820],
            0.250,
            0.200,
            0.72,
            0.14,
        ),
        (
            Mid(NECK),
            [0.0, 1.090, 0.820],
            [0.0, 1.200, 1.030],
            0.200,
            0.140,
            0.72,
            0.10,
        ),
        // Round hams.
        (
            Hind(1),
            [0.120, 1.040, -0.720],
            [0.156, 0.690, -0.752],
            0.185,
            0.092,
            0.72,
            0.13,
        ),
    ] as [Row; 5]);
    all
}

fn low(z: f32) -> f32 {
    let t = ((z - 0.50) / 0.62).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Plan {
    /// An American bison bull.
    pub fn bison(seed: u64) -> Self {
        let skull = Skull {
            rows: &[],
            big: 0.00136,
            tip: [16.0, 40.0],
            nose: [0.800, 1.400],
            lean: 0.98,
        };
        let mut rows = head(1.24);
        // Wool that stands over the forehead and between the horns.
        rows.extend([
            (
                Mid(HEAD),
                [0.0, -300.0, 170.0],
                [0.0, -392.0, 200.0],
                76.0,
                100.0,
                1.66,
                50.0,
            ),
            (
                Side(HEAD),
                [70.0, -372.0, 34.0],
                [104.0, -395.0, 30.0],
                84.0,
                108.0,
                1.0,
                50.0,
            ),
            (
                Mid(HEAD),
                [0.0, -150.0, -40.0],
                [0.0, -330.0, -78.0],
                44.0,
                92.0,
                1.10,
                50.0,
            ),
            // A heavy square muzzle.
            (
                Side(HEAD),
                [36.0, -100.0, 36.0],
                [38.0, -34.0, 38.0],
                50.0,
                44.0,
                1.0,
                26.0,
            ),
            // A short broad face, woolly down to the nostrils.
            (
                Mid(HEAD),
                [0.0, -105.0, 58.0],
                [0.0, -260.0, 100.0],
                50.0,
                84.0,
                1.50,
                40.0,
            ),
            (
                Side(HEAD),
                [44.0, -130.0, 10.0],
                [86.0, -270.0, 16.0],
                46.0,
                82.0,
                1.0,
                44.0,
            ),
        ] as [Row; 6]);
        for (_, a, b, ..) in &mut rows {
            (*a, *b) = (blunt(*a), blunt(*b));
        }
        let mut flesh = bison();
        flesh.extend(skull.place(&rows));
        let mut sheet = ox(Kind::Bison, "bison", skull, flesh, 0.945);
        sheet.muzzle = BROAD;
        if let Muzzle::Mirror(comma) = &mut sheet.muzzle {
            for (p, _) in comma {
                *p = blunt(*p);
            }
        }
        sheet.lips.0 = sheet.lips.0.map(blunt);
        sheet.mouth = blunt(sheet.mouth);
        sheet.whiskers.0 = blunt(sheet.whiskers.0);
        sheet.locks = wool(seed, &sheet);
        sheet.spine = [
            [0.0, 1.200, -0.440],
            [0.0, 1.260, 0.100],
            [0.0, 1.170, 0.700],
            [0.0, 1.190, 0.900],
        ];
        sheet.rump = [0.0, 1.200, -0.800];
        sheet.tail = [[0.0, 1.245, -0.860], [0.0, 0.840, -0.985]];
        sheet.fore[0] = [0.075, 1.480, 0.300];
        sheet.ear = [[128.0, -440.0, 92.0], [236.0, -474.0, 48.0]];
        sheet.ear_cup = [0.28, 2.0];
        sheet.horn = vec![
            ([108.0, -366.0, 138.0], 34.0),
            ([152.0, -368.0, 134.0], 33.0),
            ([188.0, -384.0, 142.0], 29.5),
            ([208.0, -412.0, 162.0], 24.0),
            ([212.0, -446.0, 192.0], 17.0),
            ([203.0, -474.0, 222.0], 9.8),
            ([193.0, -490.0, 240.0], 2.2),
        ];
        sheet.eye = [60.0, -270.0, 122.0];
        // Bright eyes that look out of the wool.
        sheet.deep = 0.46;
        sheet.eye_radius = 0.0240;
        sheet.mass = 900.0;
        sheet.ribs = 14;
        sheet.size = 1.0;
        Self::cloven(seed, sheet)
    }

    /// An African buffalo bull, whose horns meet in a boss on his forehead.
    pub fn buffalo(seed: u64) -> Self {
        let skull = Skull {
            rows: &[],
            big: 0.00120,
            tip: [16.0, 40.0],
            nose: [0.980, 1.560],
            lean: 0.56,
        };
        let mut rows = head(1.10);
        // The lower lip hides under the square front of the muzzle.
        for (_, a, b, ra, rb, w, _) in &mut rows {
            if b[2] == -30.0 {
                (a[1], b[1]) = (a[1] - 8.0, b[1] - 15.0);
                (*ra, *rb, *w) = (*ra * 0.94, *rb * 0.90, *w * 0.84);
            }
        }
        // A bulging forehead and a heavy muzzle.
        rows.extend([
            (
                Mid(HEAD),
                [0.0, -230.0, 128.0],
                [0.0, -350.0, 150.0],
                50.0,
                64.0,
                1.30,
                40.0,
            ),
            (
                Side(HEAD),
                [36.0, -96.0, 40.0],
                [38.0, -34.0, 40.0],
                50.0,
                44.0,
                1.0,
                26.0,
            ),
            // The bony brow over each eye.
            (
                Side(HEAD),
                [66.0, -304.0, 158.0],
                [98.0, -240.0, 136.0],
                23.0,
                20.0,
                1.0,
                16.0,
            ),
            // A hollow is left between eye and cheek by the bone under it.
            (
                Side(HEAD),
                [88.0, -222.0, 88.0],
                [66.0, -150.0, 66.0],
                20.0,
                16.0,
                1.0,
                18.0,
            ),
        ] as [Row; 4]);
        let mut flesh = barrel();
        flesh.extend(skull.place(&rows));
        let mut sheet = ox(Kind::Buffalo, "buffalo", skull, flesh, 0.900);
        for p in &mut sheet.spine {
            p[1] = leg(p[1], 0.965) - 0.030 * low(p[2]);
        }
        sheet.locks = switch(seed, 0.840, -0.925);
        sheet.ear = [[112.0, -372.0, 70.0], [310.0, -288.0, -30.0]];
        sheet.ear_cup = [0.40, 1.5];
        // The nostrils sit low on it, at the corners.
        sheet.muzzle = BROAD;
        if let Muzzle::Mirror(comma) = &mut sheet.muzzle {
            for (p, _) in comma {
                p[2] -= 9.0;
            }
        }
        for (k, line) in sheet.lines.iter_mut().enumerate() {
            for [_, y, _, r, _] in line {
                // Slimmer above the hock, where the flank is tucked up.
                *r *= if *y < 0.12 {
                    1.06
                } else if k == 1 && *y > 0.55 {
                    1.0
                } else {
                    1.10
                };
            }
        }
        // Two thick plates that touch, down beside the ear, then up and in.
        sheet.horn = vec![
            ([4.0, -364.0, 196.0], 40.0),
            ([21.0, -368.0, 212.0], 65.0),
            ([64.0, -380.0, 226.0], 76.0),
            ([122.0, -404.0, 200.0], 60.0),
            ([184.0, -412.0, 146.0], 49.0),
            ([254.0, -424.0, 106.0], 42.0),
            ([328.0, -426.0, 102.0], 37.0),
            ([388.0, -424.0, 142.0], 31.0),
            ([410.0, -422.0, 196.0], 24.0),
            ([394.0, -420.0, 270.0], 16.0),
            ([338.0, -418.0, 326.0], 8.0),
            ([284.0, -418.0, 352.0], 2.0),
        ];
        sheet.eye = [46.0, -274.0, 124.0];
        // Sunk under that brow.
        sheet.deep = 0.78;
        // Its mouth hangs less low than a bison's: it bows deeper to the grass.
        (sheet.graze, sheet.bow) = ([1.34, 0.40, -1.45], 0.95);
        sheet.mass = 760.0;
        sheet.size = 1.05;
        Self::cloven(seed, sheet)
    }
}

/// A tuft of coarse hair at the end of a tail.
fn switch(seed: u64, y: f32, z: f32) -> Vec<Lock> {
    let own = |k: u64| dice(seed + 7, k);
    (0..130)
        .map(|i| {
            let a = own(i) * std::f32::consts::TAU;
            Lock {
                bone: TAIL,
                root: vec3(
                    a.cos() * 0.014,
                    y - 0.120 * own(300 + i),
                    z + a.sin() * 0.014,
                ),
                way: vec3(a.cos() * 0.30, -1.0, a.sin() * 0.24),
                long: 0.15 + 0.14 * own(600 + i),
                wide: 0.012,
            }
        })
        .collect()
}

/// The face of a bison ahead of its eyes is shorter than that of a cow.
const BLUNT: f32 = 0.84;

fn blunt([x, ahead, up]: [f32; 3]) -> [f32; 3] {
    [x, ahead - (1.0 - BLUNT) * (ahead + 290.0).max(0.0), up]
}

/// From a place on that face to the same place on a cow's.
pub(crate) fn unblunt(ahead: f32) -> f32 {
    ahead + (1.0 / BLUNT - 1.0) * (ahead + 290.0).max(0.0)
}

/// The bison's mop, its beard, and the switch of its tail.
fn wool(seed: u64, sheet: &Sheet) -> Vec<Lock> {
    let own = |k: u64| dice(seed + 9, k);
    let at = |p: [f32; 3]| sheet.skull.at(blunt(p));
    let mut all = switch(seed, 0.930, -0.978);
    for i in 0..1500 {
        // Over the forehead, from horn to horn.
        let (x, t) = (own(21_000 + i) * 2.0 - 1.0, own(22_600 + i));
        let round = (1.0 - 0.8 * x * x).max(0.0).sqrt();
        let p = [
            x * 128.0,
            -240.0 - 180.0 * t,
            120.0 + (84.0 + 66.0 * t) * round,
        ];
        // None may hang into the eyes.
        if vec3(x.abs() * 128.0 - 134.0, p[1] + 268.0, p[2] - 122.0).length() < 104.0 {
            continue;
        }
        all.push(Lock {
            bone: HEAD,
            root: at(p).into(),
            way: vec3(
                1.1 * x + 0.9 * (own(24_200 + i) - 0.5),
                0.3 + 0.2 * t,
                0.75 - 0.9 * t + 0.7 * (own(25_800 + i) - 0.5),
            ),
            long: (0.060 + 0.080 * own(27_400 + i)) * (0.40 + 0.60 * t),
            wide: 0.009,
        });
    }
    for i in 0..1100 {
        // Long wool behind the horns hides the ears, and hangs beside the eye.
        let (side, t) = (if i % 2 == 0 { 1.0 } else { -1.0 }, own(41_000 + i));
        let p = [
            side * (160.0 + 46.0 * own(42_000 + i)),
            -372.0 - 70.0 * t,
            128.0 - 90.0 * own(43_000 + i),
        ];
        all.push(Lock {
            bone: HEAD,
            root: at(p).into(),
            way: vec3(
                side * (0.55 + 0.60 * own(44_000 + i)),
                -0.45,
                0.05 + 1.1 * (own(45_000 + i) - 0.5),
            ),
            long: 0.070 + 0.078 * own(46_000 + i),
            wide: 0.012,
        });
    }
    for i in 0..950 {
        // The beard hangs from the chin to the throat.
        let (x, t) = (own(6000 + i) * 2.0 - 1.0, own(7000 + i));
        let p = [x * (24.0 + 30.0 * t), -66.0 - 150.0 * t, -42.0 - 32.0 * t];
        all.push(Lock {
            bone: HEAD,
            root: at(p).into(),
            way: vec3(
                0.35 * x + 0.3 * (own(8000 + i) - 0.5),
                -1.0,
                -0.15 + 0.3 * (own(9000 + i) - 0.5),
            ),
            long: (0.16 + 0.21 * own(10_000 + i)) * (1.0 - 0.45 * (2.0 * t - 0.7).abs()),
            wide: 0.008,
        });
    }
    for i in 0..360 {
        // It starts at the corners of the mouth, over the edge of the lip.
        let (side, t) = (if i % 2 == 0 { 1.0 } else { -1.0 }, own(51_000 + i));
        let p = [
            side * (50.0 + 30.0 * t),
            -46.0 - 130.0 * t,
            -4.0 - 26.0 * own(52_000 + i),
        ];
        all.push(Lock {
            bone: HEAD,
            root: at(p).into(),
            way: vec3(
                0.25 * side + 0.3 * (own(53_000 + i) - 0.5),
                -1.0,
                -0.25 + 0.3 * (own(54_000 + i) - 0.5),
            ),
            long: 0.050 + 0.070 * own(55_000 + i),
            wide: 0.008,
        });
    }
    all
}

/// What both share: a cow's joints, on legs `high` times as long.
fn ox(kind: Kind, name: &'static str, skull: Skull, flesh: Vec<Row>, high: f32) -> Sheet {
    let up = |[x, y, z]: [f32; 3]| [x, leg(y, high), z];
    Sheet {
        name,
        sight: AnimalEye::Cow,
        coat: Coat {
            kind,
            bull: true,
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
        rump: up([0.0, 1.300, -0.800]),
        tail: [[0.0, 1.360, -0.830], [0.0, 0.760, -0.930]].map(up),
        fore: [
            [0.075, 1.370, 0.300],
            [0.172, 0.985, 0.610],
            [0.176, 0.830, 0.410],
            [0.151, 0.430, 0.452],
            [0.147, 0.150, 0.438],
            [0.147, 0.000, 0.556],
        ]
        .map(up),
        hind: [
            [0.120, 1.150, -0.620],
            [0.195, 0.850, -0.420],
            [0.152, 0.540, -0.800],
            [0.150, 0.160, -0.750],
            [0.150, 0.000, -0.632],
        ]
        .map(up),
        flesh,
        lines: [FORELEG, HINDLEG].map(|l| {
            l.map(|[x, y, z, r, w]| {
                [
                    x,
                    leg(y, high),
                    z,
                    r * if y > 0.12 { 1.22 } else { 1.10 },
                    w,
                ]
            })
            .to_vec()
        }),
        joints: [[3.6, 8.0]; 2],
        hooves: [
            Hoof {
                half: 0.035,
                long: 0.134,
                high: 0.076,
                apart: 0.071,
                dew: [0.116, 0.150, 0.015],
            },
            Hoof {
                half: 0.032,
                long: 0.130,
                high: 0.074,
                apart: 0.065,
                dew: [0.118, 0.150, 0.015],
            },
        ],
        poll: [0.0, -440.0, 130.0],
        nose: [0.0, 0.0, 40.0],
        ear: [[98.0, -430.0, 118.0], [292.0, -462.0, 74.0]],
        muzzle: Muzzle::Mirror([
            ([22.0, -40.0, 66.0], 6.0),
            ([32.0, -40.0, 48.0], 12.5),
            ([39.0, -46.0, 54.0], 8.0),
            ([42.0, -58.0, 63.0], 4.5),
        ]),
        lips: (
            [[0.0, -66.0, -6.0], [0.0, -108.0, -14.0]],
            [3.4, 11.0, 12.5],
        ),
        eye: [40.0, -290.0, 128.0],
        mouth: [0.0, -20.0, -22.0],
        whiskers: ([0.0, -45.0, 5.0], 0.045),
        horn: Vec::new(),
        ear_cup: [0.255, 2.15],
        eye_radius: 0.0222,
        deep: 0.62,
        gaze: [0.90, 0.02, 0.43],
        mass: 0.0,
        lean: 0.45,
        ribs: 13,
        locks: Vec::new(),
        easy: [0.05, 0.03, 0.0],
        high: [-0.10, -0.06, 0.12],
        graze: [1.20, 0.38, -1.60],
        bow: 0.75,
        flag: 0.5,
        gaits: gaits(1.0, 0.92),
        size: 1.0,
    }
}
