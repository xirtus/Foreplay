//! The two buffaloes: the American bison and the African buffalo.
//!
//! Both have the skull of an ox, broadened from the eyes back and put low. The
//! bison is all shoulder: a hump of 1.75 m on long spines, wool in front,
//! light hips behind. The African one is a barrel on short legs under a
//! helmet of horn.

use crate::coat::smooth;
use crate::paws::On::{self, Fore, Hind, Mid, Side};
use crate::paws::{Row, Skull};
use crate::plan::{Lock, Plan, bone::*, dice};
use crate::ridge::Ridge;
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
    (Side(HEAD), [38.0, -184.0, -44.0], [50.0, -355.0, -52.0], 29.0, 40.0, 0.8, 34.0),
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

/// Rump, thighs and hocks of a wild ox. Their joints stand as far apart as the
/// bones of African buffalo bulls are long (University of Pretoria, 21 of them:
/// thigh 400 mm, shin 384, cannon 217).
#[rustfmt::skip]
fn quarters() -> Vec<Row> {
    vec![
        // The broad muscle over the hip joint, the cords behind it, the one in
        // front, and the inside of the thigh.
        (Hind(1), [0.158, 1.020, -0.640], [0.194, 0.755, -0.580], 0.158, 0.132, 0.56, 0.07),
        (Hind(1), [0.118, 1.050, -0.765], [0.155, 0.620, -0.748], 0.086, 0.064, 0.88, 0.09),
        (Hind(1), [0.172, 1.000, -0.520], [0.206, 0.725, -0.500], 0.092, 0.072, 0.64, 0.08),
        (Hind(1), [0.095, 0.970, -0.700], [0.125, 0.700, -0.665], 0.135, 0.100, 0.66, 0.05),
        // The muscle from the hip bone down to the front of the thigh.
        (Side(PELVIS), [0.162, 1.150, -0.500], [0.186, 0.960, -0.505], 0.076, 0.088, 0.70, 0.08),
        // The broad muscle of the rump, from the hip bone back.
        (Side(PELVIS), [0.138, 1.185, -0.560], [0.128, 1.140, -0.700], 0.102, 0.092, 0.90, 0.08),
        // The fold of the flank.
        (Side(PELVIS), [0.215, 0.830, -0.390], [0.206, 0.705, -0.430], 0.036, 0.036, 0.5, 0.06),
        // The cord above the hock, and its point.
        (Hind(2), [0.164, 0.660, -0.795], [0.153, 0.480, -0.868], 0.026, 0.023, 0.8, 0.030),
        (Hind(3), [0.153, 0.485, -0.864], [0.151, 0.365, -0.836], 0.029, 0.025, 0.85, 0.022),
        // Tendons behind the cannons.
        (Fore(3), [0.152, 0.330, 0.416], [0.148, 0.170, 0.412], 0.020, 0.024, 0.8, 0.010),
        (Hind(3), [0.151, 0.350, -0.832], [0.150, 0.180, -0.795], 0.020, 0.024, 0.8, 0.010),
    ]
}

/// The trunk of a bison bull.
#[rustfmt::skip]
fn bison() -> Vec<Row> {
    let mut all = vec![
        // Deep in front, tucked up and narrow behind.
        (Mid(CHEST), [0.0, 1.020, 0.460], [0.0, 1.000, 0.120], 0.425, 0.410, 0.60, 0.04),
        (Mid(LOIN), [0.0, 1.000, 0.120], [0.0, 0.970, -0.280], 0.410, 0.370, 0.72, 0.03),
        (Mid(PELVIS), [0.0, 0.970, -0.280], [0.0, 1.020, -0.560], 0.370, 0.270, 0.72, 0.03),
        (Mid(PELVIS), [0.0, 1.020, -0.560], [0.0, 1.090, -0.740], 0.270, 0.190, 0.74, 0.03),
        // The hump stands on tall spines, narrow, and the line of the back falls
        // from it to the tail.
        (Mid(CHEST), [0.0, 1.545, 0.620], [0.0, 1.490, 0.330], 0.245, 0.215, 0.54, 0.14),
        (Mid(LOIN), [0.0, 1.490, 0.330], [0.0, 1.352, -0.060], 0.215, 0.168, 0.68, 0.14),
        (Mid(LOIN), [0.0, 1.352, -0.060], [0.0, 1.294, -0.300], 0.168, 0.130, 0.80, 0.12),
        (Mid(PELVIS), [0.0, 1.294, -0.300], [0.0, 1.290, -0.500], 0.130, 0.105, 0.95, 0.10),
        (Mid(PELVIS), [0.0, 1.290, -0.500], [0.0, 1.270, -0.760], 0.105, 0.078, 1.05, 0.09),
        (Mid(CHEST), [0.0, 1.460, 0.680], [0.0, 1.310, 0.880], 0.250, 0.235, 0.72, 0.14),
        // Hip bones and pins.
        (Side(PELVIS), [0.070, 1.250, -0.520], [0.178, 1.195, -0.480], 0.085, 0.066, 1.0, 0.12),
        (Side(PELVIS), [0.178, 1.190, -0.485], [0.160, 1.095, -0.665], 0.066, 0.094, 1.0, 0.12),
        (Side(PELVIS), [0.160, 1.095, -0.665], [0.114, 1.115, -0.822], 0.094, 0.054, 1.0, 0.10),
        (Side(PELVIS), [0.085, 1.180, -0.540], [0.070, 1.150, -0.760], 0.110, 0.082, 1.15, 0.08),
        // The neck hangs low, thick with wool.
        (Mid(CHEST), [0.0, 1.095, 0.550], [0.0, 1.155, 0.760], 0.365, 0.300, 0.72, 0.10),
        (Mid(NECK), [0.0, 1.155, 0.760], [0.0, 1.175, 0.930], 0.305, 0.264, 0.86, 0.06),
        (Mid(NAPE), [0.0, 1.175, 0.930], [0.0, 1.205, 1.030], 0.264, 0.230, 0.96, 0.06),
        // The apron of wool from the throat to between the legs.
        (Mid(NECK), [0.0, 0.935, 0.830], [0.0, 0.760, 0.690], 0.095, 0.130, 0.66, 0.10),
        (Mid(CHEST), [0.0, 0.760, 0.690], [0.0, 0.670, 0.440], 0.130, 0.125, 0.80, 0.10),
        // A short tail.
        (Mid(TAIL), [0.0, 1.290, -0.790], [0.0, 1.170, -0.890], 0.034, 0.027, 1.0, 0.05),
        (Mid(TAIL), [0.0, 1.170, -0.890], [0.0, 0.820, -0.930], 0.025, 0.012, 1.0, 0.02),
        // Shoulder and arm.
        (Fore(0), [0.078, 1.230, 0.360], [0.200, 0.960, 0.520], 0.140, 0.140, 0.52, 0.14),
        (Fore(0), [0.150, 1.100, 0.260], [0.198, 0.790, 0.370], 0.145, 0.112, 0.56, 0.10),
        (Fore(1), [0.186, 0.940, 0.540], [0.190, 0.750, 0.430], 0.112, 0.104, 0.70, 0.10),
        // Pantaloons of long hair down to the knee.
        (Fore(2), [0.180, 0.700, 0.420], [0.164, 0.450, 0.440], 0.150, 0.100, 0.82, 0.08),
        (Fore(3), [0.158, 0.430, 0.440], [0.149, 0.190, 0.430], 0.092, 0.046, 0.90, 0.05),
    ];
    all.extend(quarters());
    all
}

/// The trunk of an African buffalo bull: heavy and low, with the hips high and
/// the rump falling away behind them.
#[rustfmt::skip]
fn barrel() -> Vec<Row> {
    let mut all = vec![
        (Mid(CHEST), [0.0, 0.945, 0.460], [0.0, 0.930, 0.160], 0.390, 0.405, 0.60, 0.03),
        (Mid(LOIN), [0.0, 0.930, 0.160], [0.0, 0.915, -0.140], 0.405, 0.398, 0.76, 0.03),
        (Mid(LOIN), [0.0, 0.915, -0.140], [0.0, 0.960, -0.410], 0.398, 0.330, 0.78, 0.03),
        (Mid(PELVIS), [0.0, 0.960, -0.410], [0.0, 1.030, -0.650], 0.330, 0.225, 0.76, 0.03),
        // Withers, back, high hips, falling rump.
        (Mid(CHEST), [0.0, 1.215, 0.640], [0.0, 1.283, 0.400], 0.080, 0.080, 1.00, 0.09),
        (Mid(CHEST), [0.0, 1.283, 0.400], [0.0, 1.285, 0.080], 0.080, 0.076, 1.00, 0.09),
        (Mid(LOIN), [0.0, 1.285, 0.080], [0.0, 1.276, -0.200], 0.076, 0.074, 1.10, 0.07),
        (Mid(LOIN), [0.0, 1.276, -0.200], [0.0, 1.283, -0.480], 0.074, 0.072, 1.15, 0.07),
        (Mid(PELVIS), [0.0, 1.283, -0.480], [0.0, 1.212, -0.770], 0.072, 0.064, 1.15, 0.07),
        (Side(CHEST), [0.080, 1.261, 0.260], [0.092, 1.251, -0.060], 0.082, 0.084, 1.0, 0.10),
        (Side(LOIN), [0.092, 1.251, -0.060], [0.115, 1.251, -0.420], 0.084, 0.076, 1.2, 0.10),
        // Hip bones, back over the joint of the thigh to the pins.
        (Side(PELVIS), [0.095, 1.232, -0.530], [0.182, 1.200, -0.470], 0.080, 0.066, 1.0, 0.12),
        (Side(PELVIS), [0.182, 1.195, -0.475], [0.166, 1.090, -0.665], 0.066, 0.096, 1.0, 0.12),
        (Side(PELVIS), [0.166, 1.090, -0.665], [0.120, 1.110, -0.822], 0.096, 0.054, 1.0, 0.10),
        (Side(PELVIS), [0.088, 1.175, -0.540], [0.075, 1.130, -0.760], 0.108, 0.080, 1.2, 0.08),
        // A heavy neck, as deep as the head is long, and a breast without folds.
        (Mid(CHEST), [0.0, 1.060, 0.460], [0.0, 1.090, 0.740], 0.270, 0.225, 0.58, 0.09),
        (Mid(NECK), [0.0, 1.090, 0.740], [0.0, 1.200, 0.980], 0.225, 0.172, 0.60, 0.05),
        (Mid(NAPE), [0.0, 1.200, 0.980], [0.0, 1.310, 1.120], 0.172, 0.124, 0.72, 0.05),
        (Mid(NECK), [0.0, 1.070, 0.960], [0.0, 0.840, 0.700], 0.088, 0.120, 0.46, 0.08),
        (Mid(CHEST), [0.0, 0.830, 0.640], [0.0, 0.660, 0.460], 0.155, 0.135, 0.96, 0.09),
        // The tail.
        (Mid(TAIL), [0.0, 1.225, -0.770], [0.0, 1.120, -0.868], 0.036, 0.030, 1.0, 0.05),
        (Mid(TAIL), [0.0, 1.120, -0.868], [0.0, 0.760, -0.890], 0.026, 0.013, 1.0, 0.02),
        // Shoulder blade, triceps, upper arm and the point of the elbow.
        (Fore(0), [0.100, 1.225, 0.330], [0.180, 0.950, 0.500], 0.122, 0.128, 0.52, 0.08),
        (Fore(0), [0.155, 1.050, 0.265], [0.194, 0.780, 0.360], 0.135, 0.108, 0.56, 0.08),
        (Fore(1), [0.166, 0.930, 0.530], [0.184, 0.755, 0.430], 0.108, 0.100, 0.62, 0.11),
        (Fore(2), [0.192, 0.765, 0.300], [0.186, 0.680, 0.345], 0.036, 0.042, 0.9, 0.035),
        // The knee.
        (Fore(3), [0.157, 0.420, 0.474], [0.154, 0.360, 0.470], 0.046, 0.043, 1.10, 0.030),
        (Fore(3), [0.157, 0.418, 0.404], [0.155, 0.390, 0.396], 0.021, 0.019, 0.9, 0.025),
    ];
    all.extend(quarters());
    all
}

/// What shows through their skin: the lines of a cow, on their own bones.
/// Under the wool of a bison's shoulders none of them does.
pub(crate) fn ridges(wool: bool) -> Vec<Ridge> {
    let to = [
        (0.0, 0.0),
        (0.155, 0.155),
        (0.485, 0.395),
        (0.800, 0.700),
        (1.330, 1.260),
        (2.0, 1.93),
    ];
    let mut all = crate::cattle::ridges();
    all.retain(|(line, ..)| !wool || line[0][1] < 0.10 || line[0][0] < 0.5);
    // A bull's rump is round where a dairy cow's has hollows.
    for (line, high, _) in &mut all {
        let hollow = *high < 0.0 && line[0][1] < -0.15;
        if line[0][0] > 1.0 && (hollow || line[0][1] < -0.45) {
            *high *= 0.3;
        }
    }
    if !wool {
        // Loose skin hangs in upright folds down the neck of an old bull.
        for (i, low) in [1.02, 0.96, 0.93, 0.97, 1.03].into_iter().enumerate() {
            let z = 0.660 + 0.062 * i as f32;
            all.push((
                vec![[1.335, z + 0.030], [1.180, z + 0.012], [low, z - 0.020]],
                -17.0 - 3.0 * (i % 2) as f32,
                0.012,
            ));
            all.push((
                vec![
                    [1.300, z + 0.058],
                    [1.160, z + 0.040],
                    [low + 0.04, z + 0.010],
                ],
                8.0,
                0.018,
            ));
        }
    }
    for (line, ..) in &mut all {
        for p in line {
            let i = to.windows(2).position(|w| p[0] <= w[1].0).unwrap_or(4);
            let ((a, ta), (b, tb)) = (to[i], to[i + 1]);
            // Their hocks stand a little further back.
            p[1] -= 0.035 * smooth(-0.62, -0.75, p[1]) * smooth(0.75, 0.55, p[0]);
            p[0] = ta + (tb - ta) * (p[0] - a) / (b - a);
        }
    }
    all
}

#[rustfmt::skip]
const FORELEG: [[f32; 5]; 11] = [
    [0.186, 0.745, 0.395, 0.128, 0.60],
    [0.180, 0.640, 0.408, 0.106, 0.68],
    [0.170, 0.530, 0.426, 0.080, 0.78],
    [0.158, 0.430, 0.444, 0.064, 0.90],
    [0.155, 0.375, 0.448, 0.063, 0.92],
    [0.152, 0.310, 0.446, 0.043, 1.00],
    [0.150, 0.230, 0.443, 0.038, 1.06],
    [0.148, 0.185, 0.440, 0.042, 1.06],
    [0.147, 0.145, 0.438, 0.048, 1.06],
    [0.147, 0.110, 0.462, 0.043, 1.12],
    [0.147, 0.085, 0.482, 0.044, 1.16],
];

#[rustfmt::skip]
const HINDLEG: [[f32; 5]; 11] = [
    [0.196, 0.710, -0.590, 0.146, 0.56],
    [0.186, 0.620, -0.672, 0.130, 0.58],
    [0.173, 0.545, -0.742, 0.100, 0.62],
    [0.161, 0.475, -0.790, 0.072, 0.68],
    [0.155, 0.405, -0.814, 0.062, 0.78],
    [0.152, 0.335, -0.806, 0.043, 0.94],
    [0.150, 0.260, -0.790, 0.038, 1.02],
    [0.150, 0.195, -0.776, 0.043, 1.00],
    [0.150, 0.155, -0.770, 0.048, 1.04],
    [0.150, 0.115, -0.744, 0.042, 1.12],
    [0.150, 0.085, -0.722, 0.043, 1.16],
];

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
        let mut sheet = ox(Kind::Bison, "bison", skull, flesh);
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
        sheet.tail = [[0.0, 1.220, -0.830], [0.0, 0.820, -0.930]];
        sheet.fore[0] = [0.090, 1.360, 0.340];
        // Its cannon is long: thigh 392, shin 406, cannon 252 mm on the three
        // scanned bones of the Smithsonian.
        sheet.hind[2][1] = 0.425;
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
        // A bulging forehead and a heavy muzzle, and between them the nose
        // bones, which run straight on over the nostrils.
        rows.extend([
            (
                Mid(HEAD),
                [0.0, -110.0, 98.0],
                [0.0, -215.0, 116.0],
                28.0,
                34.0,
                1.05,
                30.0,
            ),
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
        ] as [Row; 5]);
        let mut flesh = barrel();
        flesh.extend(skull.place(&rows));
        let mut sheet = ox(Kind::Buffalo, "buffalo", skull, flesh);
        sheet.spine = [
            [0.0, 1.235, -0.440],
            [0.0, 1.200, 0.060],
            [0.0, 1.100, 0.720],
            [0.0, 1.230, 1.000],
        ];
        sheet.locks = switch(seed, 0.850, -0.888);
        sheet.ear = [[112.0, -372.0, 70.0], [310.0, -288.0, -30.0]];
        sheet.ear_cup = [0.47, 1.5];
        // The nostrils sit low on it, at the corners.
        sheet.muzzle = BROAD;
        if let Muzzle::Mirror(comma) = &mut sheet.muzzle {
            for (p, _) in comma {
                p[2] -= 9.0;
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
        sheet.eye = [40.0, -272.0, 126.0];
        // They look ahead more than a cow's, from inside the width of the horns.
        sheet.gaze = [0.80, 0.0, 0.60];
        // Sunk under that brow.
        sheet.deep = 0.66;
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
    let mut all = switch(seed, 0.930, -0.918);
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
fn ox(kind: Kind, name: &'static str, skull: Skull, flesh: Vec<Row>) -> Sheet {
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
        rump: [0.0, 1.190, -0.820],
        tail: [[0.0, 1.190, -0.840], [0.0, 0.800, -0.920]],
        fore: [
            [0.075, 1.300, 0.330],
            [0.182, 0.930, 0.555],
            [0.186, 0.720, 0.365],
            [0.155, 0.380, 0.448],
            [0.147, 0.150, 0.438],
            [0.147, 0.000, 0.556],
        ],
        hind: [
            [0.125, 1.035, -0.710],
            [0.196, 0.720, -0.510],
            [0.154, 0.400, -0.800],
            [0.150, 0.155, -0.766],
            [0.150, 0.000, -0.650],
        ],
        flesh,
        lines: [FORELEG.to_vec(), HINDLEG.to_vec()],
        joints: [[3.6, 8.0]; 2],
        hooves: [
            Hoof {
                half: 0.035,
                long: 0.134,
                high: 0.076,
                apart: 0.071,
                dew: [0.116, 0.143, 0.0125],
            },
            Hoof {
                half: 0.032,
                long: 0.130,
                high: 0.074,
                apart: 0.065,
                dew: [0.118, 0.143, 0.0125],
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
