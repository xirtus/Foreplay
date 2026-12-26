//! Cattle: the farm cow, her bull and her calf.
//!
//! Measured on a grown dairy cow of 1.43 m at the withers. The head comes from
//! eleven photographs (`tools/marks/cow.json`, mean miss 5 pixels).

use crate::paws::{On, Row, Skull};
use crate::plan::{Lock, Plan, bone::*, dice};
use crate::ridge::{Pad, Ridge};
use crate::stock::{Hoof, Muzzle, Sheet, gaits};
use crate::stock_coat::{Breed, Coat, Kind};
use On::{Fore, Hind, Mid, Side};
use bevy_math::{Vec3, vec3};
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
    // The nose bones, which run straight on over the nostrils.
    (Mid(HEAD), [0.0, -30.0, 64.0], [0.0, -110.0, 109.0], 26.0, 29.0, 1.15, 24.0),
    (Mid(HEAD), [0.0, -110.0, 109.0], [0.0, -225.0, 134.0], 29.0, 36.0, 1.15, 24.0),
    // Forehead, broad and flat, and the poll.
    (Mid(HEAD), [0.0, -265.0, 88.0], [0.0, -430.0, 111.0], 70.0, 72.0, 1.50, 30.0),
    (Side(HEAD), [42.0, -275.0, 120.0], [60.0, -430.0, 152.0], 38.0, 50.0, 1.0, 34.0),
    (Side(HEAD), [13.0, -440.0, 154.0], [15.0, -466.0, 152.0], 50.0, 46.0, 1.0, 30.0),
    // Over the eye, and the cheekbone that runs back from under it.
    (Side(HEAD), [78.0, -224.0, 131.0], [94.0, -306.0, 137.0], 18.0, 22.0, 1.0, 46.0),
    (Side(HEAD), [70.0, -172.0, 60.0], [98.0, -282.0, 82.0], 13.0, 18.0, 1.0, 44.0),
    (Side(HEAD), [102.0, -282.0, 86.0], [102.0, -400.0, 98.0], 17.0, 18.0, 1.0, 30.0),
    // The great chewing muscle, and the jaw to its corner.
    (Side(HEAD), [54.0, -296.0, 0.0], [60.0, -385.0, 2.0], 72.0, 66.0, 0.74, 36.0),
    (Side(HEAD), [45.0, -180.0, -52.0], [56.0, -345.0, -64.0], 31.0, 43.0, 0.8, 34.0),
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
        // The trunk: flat ribs at the heart, a deep round belly behind them, and
        // drawn in before the hips.
        (Mid(CHEST), [0.0, 1.010, 0.480], [0.0, 0.990, 0.180], 0.350, 0.385, 0.53 * w, 0.03),
        (Mid(LOIN), [0.0, 0.990, 0.180], [0.0, 0.975, -0.120], 0.385, 0.398, 0.82 * w, 0.03),
        (Mid(LOIN), [0.0, 0.975, -0.120], [0.0, 1.020, -0.400], 0.398, 0.335, 0.86 * w, 0.03),
        (Mid(PELVIS), [0.0, 1.020, -0.400], [0.0, 1.110, -0.640], 0.335, 0.215, 0.74 * w, 0.03),
        // Withers, the straight back, and the level rump.
        (Mid(CHEST), [0.0, 1.326, 0.360], [0.0, 1.322, 0.060], 0.070, 0.072, 0.95, 0.09),
        (Mid(LOIN), [0.0, 1.322, 0.060], [0.0, 1.321, -0.450], 0.072, 0.070, 1.10, 0.06),
        (Mid(PELVIS), [0.0, 1.321, -0.450], [0.0, 1.350, -0.800], 0.072, 0.060, 1.10, 0.05),
        // The eye of the back on both sides of the spines, out to the ends of
        // the loin's cross bones.
        (Side(CHEST), [0.080, 1.300, 0.240], [0.090, 1.300, -0.060], 0.070, 0.074, 1.0, 0.06),
        (Side(LOIN), [0.090, 1.305, -0.060], [0.150, 1.300, -0.425], 0.070, 0.066, 1.25, 0.07),
        // The hip bones: from the spine out to the hook, back over the joint of
        // the thigh to the pin.
        (Side(PELVIS), [0.106, 1.298, -0.505], [0.200 + 0.026 * lean - 0.09 * fat, 1.296 - 0.08 * fat, -0.440], 0.072, 0.050 + 0.02 * fat, 1.0, 0.10),
        (Side(PELVIS), [0.200 + 0.026 * lean - 0.09 * fat, 1.290 - 0.08 * fat, -0.445], [0.175, 1.180, -0.660], 0.050 + 0.02 * fat, 0.086, 1.0, 0.11),
        (Side(PELVIS), [0.175, 1.180, -0.660], [0.136, 1.248, -0.846], 0.086, 0.046, 1.0, 0.10),
        (Side(PELVIS), [0.090, 1.265, -0.520], [0.075, 1.265, -0.780], 0.100, 0.072, 1.25, 0.08),
        // The breast between the shoulders.
        (Mid(CHEST), [0.0, 0.900, 0.670], [0.0, 0.745, 0.510], 0.160, 0.145, 1.00 * w, 0.10),
        // The neck: deep, thin and flat.
        (Mid(CHEST), [0.0, 1.150, 0.460], [0.0, 1.175, 0.720], 0.240 * n, 0.195 * n, 0.48, 0.09),
        (Mid(NECK), [0.0, 1.185, 0.720], [0.0, 1.290, 1.000], 0.195 * n, 0.142 * n, 0.46, 0.05),
        (Mid(NAPE), [0.0, 1.290, 1.000], [0.0, 1.390, 1.162], 0.142 * n, 0.104, 0.62, 0.05),
        // The dewlap, a fold of skin from the throat to the knees.
        (Mid(NAPE), [0.0, 1.225, 1.110], [0.0, 1.070, 0.980], 0.070, 0.090 * b.dewlap, 0.28, 0.05),
        (Mid(NECK), [0.0, 1.070, 0.965], [0.0, 0.870, 0.815], 0.090 * b.dewlap, 0.105 * b.dewlap, 0.28, 0.06),
        (Mid(CHEST), [0.0, 0.870, 0.815], [0.0, 0.715, 0.600], 0.105 * b.dewlap, 0.090 * b.dewlap, 0.36, 0.08),
        // The tail lies flat between the pins.
        (Mid(TAIL), [0.0, 1.388, -0.800], [0.0, 1.300, -0.892], 0.034, 0.029, 1.0, 0.07),
        (Mid(TAIL), [0.0, 1.310, -0.890], [0.0, 0.760, -0.905], 0.026, 0.012, 1.0, 0.02),
        // Shoulder blade under its flat muscles, the triceps behind it, the
        // point of the shoulder, the upper arm and the point of the elbow.
        (Fore(0), [0.100, 1.300, 0.300], [0.170, 1.040, 0.500], 0.100, 0.110, 0.50 * w, 0.08),
        (Fore(0), [0.150, 1.150, 0.260], [0.188, 0.885, 0.360], 0.115, 0.098, 0.52 * w, 0.08),
        (Fore(1), [0.156, 1.010, 0.530], [0.178, 0.840, 0.440], 0.092, 0.092, 0.60 * w, 0.11),
        (Fore(2), [0.188, 0.845, 0.310], [0.186, 0.760, 0.350], 0.034, 0.040, 0.9, 0.035),
        // The thigh, flat on a dairy cow: the broad muscle over the joint, the
        // cords behind it down from the pin, the one in front, and the inside.
        (Hind(1), [0.178, 1.120, -0.640], [0.192, 0.840, -0.580], 0.160, 0.135, 0.48 * m, 0.07),
        (Hind(1), [0.130, 1.150, -0.790], [0.160, 0.720, -0.755], 0.076, 0.064, 0.80 * m, 0.09),
        (Hind(1), [0.185, 1.080, -0.520], [0.210, 0.820, -0.480], 0.090, 0.070, 0.60 * m, 0.08),
        (Hind(1), [0.105, 1.060, -0.710], [0.130, 0.800, -0.680], 0.145, 0.115, 0.62 * m, 0.05),
        // The fold of skin from the flank to the knee.
        (Side(PELVIS), [0.232, 0.930, -0.390], [0.215, 0.790, -0.410], 0.034, 0.034, 0.5, 0.06),
        // The cord above the hock, and its point.
        (Hind(2), [0.166, 0.760, -0.780], [0.155, 0.560, -0.842], 0.026, 0.021, 0.8, 0.030),
        (Hind(3), [0.155, 0.565, -0.838], [0.152, 0.440, -0.806], 0.027, 0.023, 0.85, 0.022),
        // The knee: a square front, and the small bone that stands out behind.
        (Fore(3), [0.157, 0.480, 0.470], [0.154, 0.415, 0.468], 0.040, 0.037, 1.10, 0.030),
        (Fore(3), [0.157, 0.478, 0.412], [0.155, 0.446, 0.404], 0.019, 0.017, 0.9, 0.025),
        // Tendons behind the cannon bones.
        (Fore(3), [0.152, 0.370, 0.420], [0.148, 0.170, 0.416], 0.017, 0.021, 0.8, 0.010),
        (Hind(3), [0.151, 0.420, -0.800], [0.150, 0.180, -0.774], 0.017, 0.021, 0.8, 0.010),
    ];
    if b.crest > 0.0 {
        let c = b.crest;
        all.extend([
            (Mid(CHEST), [0.0, 1.312, -0.040], [0.0, 1.345, 0.420], 0.070, 0.135 * c, 0.90, 0.12),
            (Mid(CHEST), [0.0, 1.345, 0.420], [0.0, 1.355, 0.600], 0.135 * c, 0.150 * c, 0.86, 0.12),
            (Mid(NECK), [0.0, 1.355, 0.600], [0.0, 1.380, 0.860], 0.150 * c, 0.130 * c, 0.86, 0.10),
            (Mid(NAPE), [0.0, 1.380, 0.860], [0.0, 1.440, 1.060], 0.130 * c, 0.080 * c, 0.86, 0.09),
        ] as [Row; 4]);
    }
    if b.udder > 0.0 {
        let u = b.udder;
        all.extend([
            (Side(PELVIS), [0.070, 0.660, -0.450], [0.062, 0.700, -0.640], 0.120 * u, 0.110 * u, 0.86, 0.070),
            (Side(PELVIS), [0.060, 0.735, -0.230], [0.072, 0.690, -0.400], 0.055 * u, 0.110 * u, 1.0, 0.09),
            (Side(PELVIS), [0.070, 0.672 - 0.120 * u, -0.460], [0.074, 0.606 - 0.120 * u, -0.455], 0.015, 0.011, 1.0, 0.014),
            (Side(PELVIS), [0.062, 0.706 - 0.112 * u, -0.610], [0.064, 0.640 - 0.112 * u, -0.610], 0.015, 0.011, 1.0, 0.014),
        ] as [Row; 4]);
    }
    all
}

/// What swings on her when she walks: name, bones, whether it is on both sides,
/// from where to where, half its height and thickness, how deep it is soft.
/// The places are those of [`body`]. Measured on 29 Holsteins with ultrasound
/// (openagrar.de, SD2016357): 13 mm of fat over the rump, so on her thigh; 8 mm
/// on the flank, so 28 mm for a fold of two layers with 6 mm of skin each. The
/// other depths, and that skin, are estimates.
#[rustfmt::skip]
pub(crate) fn pads(milk: bool) -> Vec<Pad> {
    let mut all = vec![
        ("throat fold", [NAPE, NECK], false, [0.0, 1.190, 1.090], [0.0, 1.040, 0.970], [0.080, 0.024], 0.060),
        ("dewlap", [NECK, CHEST], false, [0.0, 1.040, 0.950], [0.0, 0.840, 0.815], [0.100, 0.028], 0.080),
        ("brisket", [CHEST, NECK], false, [0.0, 0.830, 0.810], [0.0, 0.690, 0.590], [0.100, 0.040], 0.080),
        ("belly", [LOIN, CHEST], false, [0.0, 0.640, 0.180], [0.0, 0.640, -0.260], [0.080, 0.240], 0.045),
        ("flank fold", [PELVIS, LOIN], true, [0.226, 0.950, -0.385], [0.212, 0.780, -0.400], [0.050, 0.018], 0.028),
        ("thigh", [PELVIS, LOIN], true, [0.200, 1.080, -0.620], [0.205, 0.800, -0.600], [0.130, 0.060], 0.013),
    ];
    if milk {
        all.extend([
            ("fore udder", [PELVIS, LOIN], true, [0.066, 0.690, -0.240], [0.070, 0.640, -0.430], [0.100, 0.090], 0.110),
            ("hind udder", [PELVIS, LOIN], true, [0.070, 0.640, -0.450], [0.062, 0.690, -0.640], [0.120, 0.090], 0.128),
        ]);
    }
    all.into_iter()
        .map(|(name, bones, both_sides, a, b, [high, thick], deep)| {
            let (a, b) = (Vec3::from(a), Vec3::from(b));
            Pad {
                name,
                bones,
                both_sides,
                centre: 0.5 * (a + b),
                along: (b - a).normalize(),
                half: vec3(0.5 * a.distance(b) + 0.03, high, thick),
                deep,
            }
        })
        .collect()
}

/// What shows through her skin: see [`crate::ridge`].
pub(crate) fn ridges() -> Vec<Ridge> {
    let l = |points: &[[f32; 2]], high: f32, wide: f32| (points.to_vec(), high, wide);
    let mut all = vec![
        // The edge of the loin over the hollow before the hip.
        l(&[[1.318, -0.060], [1.312, -0.400]], 5.0, 0.026),
        // The fold from the flank to the belly.
        l(
            &[[1.000, -0.420], [0.870, -0.375], [0.790, -0.310]],
            9.0,
            0.028,
        ),
        // The joint of the thigh.
        l(&[[1.140, -0.690]], 7.0, 0.050),
        // Behind and before the shoulder blade, and its spine.
        l(
            &[[1.290, 0.170], [1.080, 0.165], [0.880, 0.225]],
            -10.0,
            0.045,
        ),
        l(
            &[[1.310, 0.310], [1.190, 0.400], [1.060, 0.490]],
            6.0,
            0.016,
        ),
        l(
            &[[1.300, 0.420], [1.150, 0.530], [1.060, 0.610]],
            -5.0,
            0.028,
        ),
        // The groove of the neck where the great vein lies.
        l(
            &[[1.240, 1.020], [1.110, 0.860], [0.980, 0.700]],
            -4.0,
            0.028,
        ),
        // The vein to the udder.
        l(
            &[[0.700, -0.290], [0.650, -0.080], [0.655, 0.140]],
            4.0,
            0.013,
        ),
        // Before the cord of the hock, and before the tendons of the cannons.
        l(&[[0.700, -0.735], [0.560, -0.795]], -5.0, 0.016),
        l(&[[0.420, -0.778], [0.210, -0.758]], -4.0, 0.007),
        l(&[[0.370, 0.436], [0.200, 0.432]], -4.0, 0.007),
    ];
    all.extend(plate());
    // The ribs behind the shoulder: the last ones have the least on them.
    for i in 0..7 {
        let t = i as f32 / 6.0;
        let z = 0.120 - 0.058 * i as f32;
        let low = 0.800 + 0.200 * t * t;
        let mid = 0.5 * (1.250 + low);
        all.push(l(
            &[[1.250, z], [mid, z - 0.055], [low, z - 0.085]],
            1.5 + 7.5 * t * t,
            0.017,
        ));
    }
    all
}

/// What Dittrich shaded on a living cow, and the edges of the muscles he drew
/// under her skin (Ellenberger, Baum and Dittrich, Das Rind, plates I and II,
/// about 1900, out of copyright), traced in points of the plate.
#[rustfmt::skip]
fn plate() -> Vec<Ridge> {
    // Laid over our cow by the elbow, the stifle, the hip bone and the pin bone.
    let on = |ahead: f32| move |&[x, y]: &[f32; 2]| [0.800 + (520.0 - y) * 0.001_63, 0.330 + ahead - (x - 640.0) * 0.001_526];
    let l = |points: &[[f32; 2]], high: f32, wide: f32| (points.iter().map(on(0.0)).collect::<Vec<_>>(), 1.7 * high, 1.15 * wide);
    // Her shoulder stands a little further ahead than ours.
    let s = |points: &[[f32; 2]], high: f32, wide: f32| (points.iter().map(on(-0.055)).collect::<Vec<_>>(), 1.7 * high, 1.15 * wide);
    vec![
        // The hollow of the flank under the loin, and the rim below it.
        l(&[[975.0, 218.0], [1050.0, 212.0], [1120.0, 222.0]], -7.0, 0.055),
        l(&[[985.0, 262.0], [1050.0, 276.0], [1115.0, 250.0]], 4.0, 0.022),
        // The long hollow from the hip down before the thigh.
        l(&[[1152.0, 225.0], [1140.0, 330.0], [1098.0, 450.0]], -8.0, 0.050),
        // The tensor of the thigh's sheath, full before the thigh bone.
        l(&[[1185.0, 290.0], [1200.0, 360.0], [1205.0, 425.0]], 4.5, 0.045),
        // Between the hip bone and the joint, under the gluteus.
        l(&[[1165.0, 262.0], [1225.0, 250.0], [1275.0, 268.0]], -5.5, 0.026),
        // The front edge of the biceps femoris.
        l(&[[1290.0, 262.0], [1262.0, 350.0], [1246.0, 430.0]], -4.5, 0.018),
        // Between its two heads.
        l(&[[1345.0, 270.0], [1318.0, 380.0], [1322.0, 470.0]], -3.0, 0.016),
        // Between it and the semitendinosus.
        l(&[[1392.0, 250.0], [1376.0, 380.0], [1366.0, 510.0]], -6.0, 0.017),
        // The oblique muscle of the belly thins out into its sheet of tendon.
        l(&[[1092.0, 300.0], [1035.0, 440.0], [900.0, 520.0], [800.0, 545.0]], -3.0, 0.045),
        // The spine of the shoulder blade, the hollows of both its muscles.
        s(&[[552.0, 190.0], [505.0, 290.0], [474.0, 380.0]], 5.0, 0.013),
        s(&[[618.0, 262.0], [570.0, 360.0], [520.0, 440.0]], -4.0, 0.017),
        s(&[[430.0, 250.0], [428.0, 330.0], [470.0, 420.0]], -4.0, 0.022),
        // The heads of the triceps.
        s(&[[606.0, 330.0], [596.0, 400.0], [628.0, 478.0]], -3.5, 0.015),
        // The fold above the elbow, where the arm goes into the trunk.
        s(&[[505.0, 470.0], [560.0, 494.0], [636.0, 508.0]], -1.8, 0.024),
        // Skin in folds round the throat, and down to the brisket.
        l(&[[300.0, 215.0], [290.0, 320.0], [300.0, 400.0]], -2.2, 0.009),
        l(&[[322.0, 220.0], [312.0, 320.0], [330.0, 410.0]], -2.4, 0.009),
        l(&[[352.0, 250.0], [336.0, 340.0], [382.0, 440.0], [470.0, 560.0]], -3.0, 0.011),
        l(&[[376.0, 330.0], [418.0, 430.0], [494.0, 520.0]], -2.6, 0.010),
        // The serratus, tooth by tooth, behind the elbow.
        l(&[[700.0, 405.0], [735.0, 445.0], [715.0, 490.0]], -1.4, 0.022),
        l(&[[745.0, 395.0], [775.0, 435.0], [760.0, 475.0]], -1.4, 0.022),
        // Between the muscles of the forearm.
        l(&[[556.0, 560.0], [552.0, 680.0]], -2.6, 0.008),
        l(&[[592.0, 550.0], [580.0, 660.0]], -2.6, 0.008),
    ]
}

pub(crate) const FORELEG: [[f32; 5]; 11] = [
    [0.186, 0.830, 0.395, 0.122, 0.58],
    [0.180, 0.720, 0.408, 0.098, 0.66],
    [0.170, 0.600, 0.426, 0.070, 0.78],
    [0.158, 0.490, 0.446, 0.054, 0.90],
    [0.155, 0.430, 0.450, 0.054, 0.92],
    [0.152, 0.355, 0.446, 0.034, 1.00],
    [0.150, 0.250, 0.443, 0.030, 1.06],
    [0.148, 0.190, 0.440, 0.034, 1.06],
    [0.147, 0.145, 0.438, 0.043, 1.06],
    [0.147, 0.110, 0.462, 0.039, 1.12],
    [0.147, 0.085, 0.482, 0.040, 1.16],
];

pub(crate) const HINDLEG: [[f32; 5]; 11] = [
    [0.198, 0.810, -0.570, 0.140, 0.54],
    [0.188, 0.710, -0.645, 0.124, 0.56],
    [0.174, 0.630, -0.710, 0.094, 0.60],
    [0.162, 0.560, -0.764, 0.068, 0.68],
    [0.155, 0.490, -0.784, 0.054, 0.78],
    [0.152, 0.410, -0.774, 0.036, 0.94],
    [0.150, 0.300, -0.762, 0.031, 1.02],
    [0.150, 0.205, -0.754, 0.038, 1.00],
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
            lean: 0.34 - 0.10 * beef,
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
                        -0.912 + a.sin() * 0.014,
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
            rump: [0.0, 1.300, -0.850],
            tail: [[0.0, 1.360, -0.860], [0.0, 0.760, -0.960]],
            fore: [
                [0.075, 1.370, 0.300],
                [0.186, 1.000, 0.560],
                [0.186, 0.780, 0.368],
                [0.155, 0.430, 0.450],
                [0.147, 0.150, 0.438],
                [0.147, 0.000, 0.556],
            ],
            hind: [
                [0.130, 1.130, -0.690],
                [0.200, 0.810, -0.490],
                [0.154, 0.485, -0.768],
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
