//! Pigs: the farm sow, and the wild boar she comes from.
//!
//! The sow is 0.84 m at the shoulder. Her head comes from eight photographs
//! (`tools/marks/pig.json`, mean miss 5 pixels). The boar has the same bones:
//! a longer, straighter face, high narrow shoulders and hardly any rump.

use crate::coat::smooth;
use crate::paws::{On, Row, Skull};
use crate::plan::{Lock, Plan, bone::*, dice};
use crate::ridge::{Pad, Ridge};
use crate::stock::{Hoof, Muzzle, Sheet, gaits};
use crate::stock_coat::{Coat, Kind, Sty};
use On::{Fore, Hind, Mid, Side};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

/// Millimetres: out, ahead of the front teeth, up from their line. `long`
/// stretches the face in front of the eyes.
#[rustfmt::skip]
fn head(long: f32, boar: bool) -> Vec<Row> {
    let k = f32::from(u8::from(boar));
    let mut rows: Vec<Row> = vec![
        // The snout: a round beam on a deep face.
        (Mid(HEAD), [0.0, -130.0, 59.0 + 5.0 * k], [0.0, 2.0 - 15.0 * k, 32.0 + 12.0 * k], 61.0 - 9.0 * k, 36.0 - 1.0 * k, 0.98, 20.0),
        (Mid(HEAD), [0.0, -130.0, 64.0 + 4.0 * k], [0.0, -235.0, 98.0 - 22.0 * k], 65.0 - 3.0 * k, 86.0 - 19.0 * k, 1.0, 26.0),
        (Mid(HEAD), [0.0, -235.0, 108.0 - 32.0 * k], [0.0, -285.0, 118.0 - 26.0 * k], 82.0 - 15.0 * k, 76.0 - 10.0 * k, 1.0, 26.0),
        // Lower jaw and chin.
        (Mid(HEAD), [0.0, -150.0, -20.0 + 20.0 * k], [0.0, -34.0 + 14.0 * k, -26.0 + 17.0 * k], 58.0 - 14.0 * k, 22.0 - k, 1.20, 20.0),
        // Cheeks and jowls: the jaw falls away steeply behind the chin.
        (Mid(HEAD), [0.0, -140.0, -40.0 + 38.0 * k], [0.0, -250.0, -92.0 + 92.0 * k], 48.0 - 2.0 * k, 88.0 - 28.0 * k, 1.15, 40.0),
        (Side(HEAD), [40.0, -116.0 - 22.0 * k, 24.0], [58.0 - 19.0 * k, -236.0 - 14.0 * k, 26.0 - 4.0 * k], 40.0 - 3.0 * k, 62.0 - 11.0 * k, 0.92, 40.0),
        (Mid(HEAD), [0.0, -180.0, -10.0 + 18.0 * k], [0.0, -290.0, -20.0 + 38.0 * k], 54.0, 84.0 - 14.0 * k, 1.12 - 0.12 * k, 40.0),
        // The brow over the eye, and the cheekbone under it.
        if boar {
            (Side(HEAD), [47.0, -140.0, 130.0], [58.0, -182.0, 137.0], 9.0, 14.0, 1.0, 24.0)
        } else {
            (Side(HEAD), [44.0, -146.0, 122.0], [58.0, -192.0, 130.0], 9.0, 14.0, 1.0, 38.0)
        },
        (Side(HEAD), [50.0, -120.0, 70.0], [66.0, -190.0, 78.0], 12.0, 18.0, 1.0, 30.0),
        // Root of the ear: a boar's is thick with muscle.
        if boar {
            (Side(HEAD), [46.0, -240.0, 134.0], [64.0, -234.0, 158.0], 28.0, 17.0, 1.0, 34.0)
        } else {
            (Side(HEAD), [44.0, -262.0, 100.0], [70.0, -240.0, 152.0], 40.0, 17.0, 1.0, 26.0)
        },
        // Folds of skin over the disc.
        (Mid(HEAD), [-24.0, 18.0 - 16.0 * k, 46.0 + 18.0 * k], [24.0, 18.0 - 16.0 * k, 46.0 + 18.0 * k], 7.0 - 1.5 * k, 7.0 - 1.5 * k, 1.0, 14.0),
        (Mid(HEAD), [-22.0, -2.0 - 16.0 * k, 54.0 + 9.0 * k], [22.0, -2.0 - 16.0 * k, 54.0 + 9.0 * k], 6.0 - k, 6.0 - k, 1.0, 13.0),
    ];
    // The disc: a flat plate that leans back below, thicker at its rim, and
    // hardly wider than the snout behind it.
    // A boar's is thin at the rim and sits close on a wide snout.
    let (rim, collar) = (10.5 - 5.5 * k, 8.4 - 2.4 * k);
    let (dish, tilt) = (5.5 - 5.5 * k, 9.0 + 8.0 * k);
    let (neck, sunk, soft) = (0.90 - 0.06 * k, 17.0 - 12.0 * k, 9.0 + 5.0 * k);
    let k = 0.86 - 0.18 * k;
    let half = |u: f32| 47.0 * (1.0 - ((u - 37.0) / 45.0).powi(2)).max(0.0).sqrt();
    let (on, low) = if boar { (11.0, 43.0) } else { (30.0, 16.0) };
    let at = |x: f32, u: f32| [x * k, on + tilt * (u / 78.0), low + (u - 37.0) * k];
    for i in 0..=16 {
        let u = 2.0 + 70.0 * i as f32 / 16.0;
        let w = (half(u) - 9.0).max(6.0);
        let sunk = |[x, z, y]: [f32; 3]| [x, z - dish, y];
        let flat = if boar { rim - 0.7 } else { 7.2 };
        rows.push((Mid(HEAD), sunk(at(-w, u)), sunk(at(w, u)), flat * k, flat * k, 1.0, 7.0));
    }
    for i in 0..40 {
        let p = |i: usize| {
            let (s, c) = (i as f32 / 40.0 * std::f32::consts::TAU).sin_cos();
            // A notch in the middle of its lower edge.
            let dip = 3.5 * (-(c * 4.0).powi(2)).exp() * f32::from(u8::from(s < 0.0));
            at(39.5 * c, 37.0 + (37.0 - dip) * s)
        };
        rows.push((Mid(HEAD), p(i), p(i + 1), rim * k, rim * k, 1.0, 5.0));
        // It sits on the end of the beam.
        let q = |i: usize| p(i).map(|v| v * neck);
        let back = |[x, z, u]: [f32; 3]| [x, z - sunk, u + 4.0];
        rows.push((Mid(HEAD), back(q(i)), back(q(i + 1)), collar, collar, 1.0, soft));
    }
    if boar {
        // The pouch that a tusk lifts.
        rows.push((Side(HEAD), [35.0, -50.0, 27.0], [40.0, -74.0, 24.0], 11.0, 13.0, 1.0, 18.0));
    }
    for (_, a, b, ..) in &mut rows {
        (*a, *b) = (stretch(*a, long), stretch(*b, long));
    }
    rows
}

/// The soft fat of a sow's head and neck, part by part, in millimetres of her
/// skull. Each hangs from its own bone, so that whoever moves flesh can let it
/// swing by itself.
#[rustfmt::skip]
pub(crate) fn fat() -> [(&'static str, Row); 5] {
    [
        // Hangs behind the corner of the mouth, under the cheek.
        ("jowl", (Side(HEAD), [40.0, -158.0, -26.0], [58.0, -236.0, -46.0], 30.0, 44.0, 1.0, 24.0)),
        // From behind the ear down to the throat, like a collar.
        ("neck fat, upper", (Side(NAPE), [70.0, -292.0, 104.0], [92.0, -312.0, 20.0], 48.0, 58.0, 0.9, 34.0)),
        ("neck fat, lower", (Side(NAPE), [92.0, -312.0, 20.0], [50.0, -292.0, -86.0], 58.0, 54.0, 0.9, 34.0)),
        ("throat", (Mid(HEAD), [0.0, -196.0, -84.0], [0.0, -262.0, -118.0], 40.0, 50.0, 1.25, 26.0)),
        ("dewlap", (Mid(NAPE), [0.0, -262.0, -118.0], [0.0, -330.0, -120.0], 50.0, 56.0, 1.25, 34.0)),
    ]
}

/// Fat and loose skin of a sow that hang and swing, for whoever moves her.
/// Only the depth of the ham is measured (heavy pigs, hrcak.srce.hr/file/157606);
/// jowl, neck, throat, dewlap, brisket, folds and belly are estimates.
pub(crate) fn pads() -> Vec<Pad> {
    let mut all: Vec<Pad> = fat()
        .into_iter()
        .map(|(name, (on, a, b, ra, rb, wide, _))| {
            let (bone, side) = match on {
                Side(b) => (b, true),
                Mid(b) => (b, false),
                _ => (HEAD, false),
            };
            let (a, b) = (Vec3::from(SOW_SKULL.at(a)), Vec3::from(SOW_SKULL.at(b)));
            let r = 0.5 * (ra + rb) * SOW_SKULL.big;
            Pad {
                name,
                bones: [bone, if bone == HEAD { NAPE } else { NECK }],
                both_sides: side,
                centre: 0.5 * (a + b),
                along: (b - a).normalize_or(Vec3::Z),
                half: vec3(0.5 * a.distance(b) + r, r, r * wide),
                deep: r,
            }
        })
        .collect();
    let mut add =
        |name, bones, both_sides, centre: [f32; 3], along: [f32; 3], half: [f32; 3], deep| {
            all.push(Pad {
                name,
                bones,
                both_sides,
                centre: centre.into(),
                along: Vec3::from(along).normalize(),
                half: half.into(),
                deep,
            });
        };
    let z = [0.0, 0.0, 1.0];
    add(
        "brisket fat",
        [CHEST, NECK],
        false,
        [0.0, 0.380, 0.385],
        z,
        [0.110, 0.070, 0.090],
        0.045,
    );
    add(
        "shoulder fold",
        [CHEST, LOIN],
        true,
        [0.165, 0.470, 0.130],
        [0.0, 1.0, 0.1],
        [0.130, 0.030, 0.025],
        0.020,
    );
    add(
        "belly",
        [LOIN, CHEST],
        false,
        [0.0, 0.350, -0.080],
        z,
        [0.300, 0.080, 0.160],
        0.050,
    );
    add(
        "flank fold",
        [LOIN, PELVIS],
        true,
        [0.165, 0.470, -0.250],
        [0.0, 1.0, 0.25],
        [0.120, 0.045, 0.030],
        0.030,
    );
    add(
        // 22 mm under the skin of the ham, heavy pigs of 167 kg.
        "ham",
        [PELVIS, LOIN],
        true,
        [0.150, 0.520, -0.450],
        [0.0, 1.0, 0.0],
        [0.180, 0.130, 0.080],
        0.022,
    );
    all
}

/// The folds of her face, traced from a photograph: ahead and up on the skull
/// in millimetres, how high (less than nothing is a groove) and how wide.
#[rustfmt::skip]
fn creases() -> Vec<Ridge> {
    let skull = SOW_SKULL;
    let l = |points: &[[f32; 2]], high: f32, wide: f32| {
        let at = |&[z, y]: &[f32; 2]| {
            let [_, y, z] = skull.at([0.0, z, y]);
            [y, z]
        };
        (points.iter().map(at).collect::<Vec<_>>(), high, wide * 0.001)
    };
    vec![
        // From under the ear down behind the cheek, and the soft fold behind it.
        l(&[[-188.0, 96.0], [-198.0, 50.0], [-190.0, 6.0], [-160.0, -46.0]], -8.0, 21.0),
        l(&[[-214.0, 104.0], [-226.0, 50.0], [-228.0, -6.0]], 4.0, 24.0),
        // The collar of fat behind that.
        l(&[[-284.0, 40.0], [-280.0, -10.0], [-256.0, -56.0], [-214.0, -96.0]], -6.0, 23.0),
        // Behind the swelling of the snout, up from the corner of the mouth.
        l(&[[-74.0, -2.0], [-82.0, 22.0], [-78.0, 48.0]], -5.5, 7.0),
        l(&[[-52.0, 20.0], [-56.0, 50.0]], 3.5, 17.0),
        // Skin that wrinkles where the snout pushes back.
        l(&[[2.0, 14.0], [0.0, 44.0], [4.0, 66.0]], -2.6, 3.5),
        l(&[[-12.0, 18.0], [-15.0, 46.0], [-11.0, 68.0]], -2.0, 3.5),
        // From the inner corner of the eye.
        l(&[[-86.0, 95.0], [-72.0, 79.0], [-56.0, 68.0]], -1.8, 5.0),
        // The chewing muscle, the round back of the cheek.
        l(&[[-156.0, 38.0], [-158.0, 2.0]], 5.0, 34.0),
        // The lower edge of the ring muscle round the eye.
        l(&[[-82.0, 86.0], [-102.0, 74.0], [-124.0, 76.0], [-138.0, 92.0]], -2.2, 6.0),
        // The cheekbone, from the eye back to the ear.
        l(&[[-146.0, 102.0], [-168.0, 104.0], [-188.0, 108.0]], 2.5, 12.0),
        // The slanting muscle down to the corner of the mouth.
        l(&[[-118.0, 50.0], [-102.0, 32.0], [-86.0, 16.0]], 3.0, 11.0),
    ]
}

/// How a sow carries her head.
const SOW_SKULL: Skull = Skull {
    rows: &[],
    big: 0.00114,
    tip: [36.0, 38.0],
    nose: [0.400, 0.975],
    lean: 0.50,
};

/// A longer snout; what lies behind the eyes moves back with them.
fn stretch([x, z, y]: [f32; 3], long: f32) -> [f32; 3] {
    [
        x,
        (z + 130.0).max(0.0) * long + (z + 130.0).min(0.0) - 130.0 - 170.0 * (long - 1.0),
        y,
    ]
}

/// Where the ridge of the back runs, every seven centimetres from the nape to
/// the tail: height and place along the body. Worked out from the bodies below
/// so that the skin over it is one even arch, without a wave where two of their
/// parts meet.
#[rustfmt::skip]
const SOW_BACK: [[f32; 2]; 16] = [[0.579, 0.520], [0.597, 0.449], [0.600, 0.379], [0.616, 0.308], [0.657, 0.237], [0.705, 0.167], [0.716, 0.096], [0.734, 0.025], [0.754, -0.045], [0.769, -0.116], [0.781, -0.187], [0.791, -0.257], [0.785, -0.328], [0.752, -0.399], [0.700, -0.469], [0.662, -0.540]];
#[rustfmt::skip]
const BOAR_BACK: [[f32; 2]; 16] = [[0.733, 0.520], [0.758, 0.449], [0.778, 0.379], [0.794, 0.308], [0.807, 0.237], [0.817, 0.167], [0.820, 0.096], [0.818, 0.025], [0.816, -0.045], [0.816, -0.116], [0.819, -0.187], [0.822, -0.257], [0.818, -0.328], [0.793, -0.399], [0.714, -0.469], [0.626, -0.540]];

/// The ridge of the back as one row of flesh.
fn ridge(line: &[[f32; 2]], wide: f32) -> Vec<Row> {
    let thick = |z: f32| 0.100 - 0.105 * (-0.400 - z).max(0.0);
    line.windows(2)
        .map(|p| {
            let [[y, z], [to, end]] = [p[0], p[1]];
            let on = match 0.5 * (z + end) {
                z if z > 0.03 => CHEST,
                z if z > -0.29 => LOIN,
                _ => PELVIS,
            };
            let (a, b) = ([0.0, y, z], [0.0, to, end]);
            (Mid(on), a, b, thick(z), thick(end), wide, 0.080)
        })
        .collect()
}

/// Trunk, shoulders and hams of a sow, laid over a photograph. Her arms and
/// hams run upright and hardly taper, or their ends would show as creases on
/// skin this smooth.
#[rustfmt::skip]
fn sow(tail: Vec<Row>) -> Vec<Row> {
    let mut all: Vec<Row> = vec![
        // Trunk: a sow is higher over the hips than over the shoulders.
        (Mid(CHEST), [0.000, 0.562, 0.300], [0.000, 0.592, 0.060], 0.224, 0.234, 0.760, 0.040),
        (Mid(LOIN), [0.000, 0.592, 0.060], [0.000, 0.612, -0.210], 0.234, 0.236, 0.840, 0.030),
        (Mid(PELVIS), [0.000, 0.612, -0.210], [0.000, 0.640, -0.430], 0.236, 0.210, 0.860, 0.030),
        (Mid(PELVIS), [0.000, 0.582, -0.400], [0.000, 0.641, -0.575], 0.160, 0.112, 1.080, 0.060),
        // Belly.
        (Mid(LOIN), [0.000, 0.468, 0.130], [0.000, 0.490, -0.220], 0.166, 0.158, 1.080, 0.140),
        // Her milk glands, fuller towards the hams.
        (Side(LOIN), [0.062, 0.366, 0.040], [0.060, 0.352, -0.250], 0.046, 0.072, 0.900, 0.110),
        // Neck, as thick as the trunk and level with it below: no throat shows
        // between the jowls and the breast.
        (Mid(CHEST), [0.000, 0.552, 0.300], [0.000, 0.548, 0.500], 0.216, 0.194, 0.840, 0.080),
        (Mid(NECK), [0.000, 0.548, 0.500], [0.000, 0.565, 0.620], 0.194, 0.160, 0.880, 0.050),
        (Mid(NAPE), [0.000, 0.565, 0.620], [0.000, 0.590, 0.700], 0.160, 0.132, 0.930, 0.040),
        (Mid(CHEST), [0.000, 0.465, 0.440], [0.000, 0.440, 0.330], 0.106, 0.098, 1.250, 0.080),
        // Shoulder blade, triceps, arm and elbow.
        (Fore(0), [0.100, 0.660, 0.250], [0.140, 0.500, 0.340], 0.108, 0.104, 0.620, 0.085),
        (Fore(0), [0.128, 0.560, 0.205], [0.142, 0.415, 0.264], 0.100, 0.060, 0.560, 0.085),
        (Fore(1), [0.134, 0.490, 0.360], [0.144, 0.385, 0.312], 0.070, 0.056, 0.640, 0.080),
        (Fore(2), [0.150, 0.385, 0.300], [0.148, 0.250, 0.297], 0.056, 0.044, 0.860, 0.060),
        (Fore(2), [0.158, 0.400, 0.228], [0.154, 0.340, 0.246], 0.026, 0.030, 0.900, 0.030),
        // Ham: round and firm, with the cords behind it running into the shank.
        (Hind(1), [0.108, 0.610, -0.400], [0.134, 0.470, -0.390], 0.160, 0.132, 0.640, 0.090),
        (Hind(1), [0.100, 0.590, -0.515], [0.136, 0.400, -0.520], 0.104, 0.076, 0.820, 0.080),
        (Hind(2), [0.146, 0.420, -0.480], [0.145, 0.240, -0.548], 0.088, 0.050, 0.760, 0.070),
        (Side(PELVIS), [0.158, 0.560, -0.200], [0.134, 0.400, -0.300], 0.034, 0.044, 0.500, 0.140),
        (Hind(2), [0.145, 0.320, -0.520], [0.142, 0.250, -0.582], 0.020, 0.018, 0.800, 0.030),
        (Hind(3), [0.142, 0.248, -0.580], [0.141, 0.190, -0.570], 0.022, 0.019, 0.900, 0.020),
    ];
    // Two rows of seven teats.
    for i in 0..7 {
        let z = 0.230 - 0.078 * i as f32;
        all.push((Side(if i < 2 { CHEST } else { LOIN }), [0.070, 0.315 - 0.004 * i as f32, z], [0.074, 0.302 - 0.006 * i as f32, z], 0.012, 0.0075, 1.0, 0.016));
    }
    all.splice(4..4, ridge(&SOW_BACK, 1.0));
    all.extend(tail);
    all
}

/// The same of a wild boar: narrow, and highest over the shoulders. Grown ones
/// weigh 111 kg, stand 0.86 to 0.91 m high and are 0.50 m deep and 1.16 m round
/// the chest (Šprem 2011, 41 of them in two regions; Drimaj 2019: 106 kg, up to
/// 145, 16 males). A big male of 123 kg is drawn here.
#[rustfmt::skip]
fn wild_boar(tail: Vec<Row>) -> Vec<Row> {
    let mut all: Vec<Row> = vec![
        (Mid(CHEST), [0.000, 0.655, 0.300], [0.000, 0.655, 0.060], 0.214, 0.204, 0.550, 0.040),
        (Mid(LOIN), [0.000, 0.655, 0.060], [0.000, 0.675, -0.210], 0.204, 0.162, 0.580, 0.030),
        (Mid(PELVIS), [0.000, 0.675, -0.210], [0.000, 0.685, -0.430], 0.162, 0.138, 0.560, 0.030),
        (Mid(PELVIS), [0.000, 0.640, -0.420], [0.000, 0.640, -0.540], 0.140, 0.095, 0.900, 0.060),
        // Belly.
        (Mid(LOIN), [0.000, 0.560, 0.120], [0.000, 0.612, -0.200], 0.106, 0.084, 0.900, 0.070),
        // Neck, as thick as the trunk.
        (Mid(CHEST), [0.000, 0.670, 0.300], [0.000, 0.672, 0.500], 0.186, 0.156, 0.470, 0.070),
        (Mid(NECK), [0.000, 0.672, 0.500], [0.000, 0.660, 0.610], 0.158, 0.134, 0.500, 0.050),
        (Mid(NAPE), [0.000, 0.660, 0.610], [0.000, 0.672, 0.675], 0.150, 0.094, 0.820, 0.050),
        (Mid(CHEST), [0.000, 0.590, 0.420], [0.000, 0.550, 0.320], 0.092, 0.090, 0.860, 0.070),
        // Shoulder blade, triceps, arm and elbow.
        (Fore(0), [0.056, 0.780, 0.250], [0.100, 0.545, 0.340], 0.100, 0.086, 0.460, 0.070),
        (Fore(0), [0.086, 0.650, 0.205], [0.112, 0.430, 0.265], 0.090, 0.052, 0.460, 0.055),
        (Fore(1), [0.106, 0.535, 0.365], [0.108, 0.400, 0.300], 0.066, 0.048, 0.600, 0.060),
        (Fore(2), [0.112, 0.425, 0.228], [0.116, 0.355, 0.254], 0.022, 0.026, 0.900, 0.030),
        // Hip, ham, the cords behind it, and the shank.
        (Side(PELVIS), [0.046, 0.785, -0.340], [0.082, 0.735, -0.310], 0.060, 0.048, 1.000, 0.070),
        (Hind(1), [0.070, 0.640, -0.410], [0.100, 0.465, -0.380], 0.122, 0.058, 0.460, 0.050),
        (Hind(1), [0.062, 0.620, -0.500], [0.110, 0.310, -0.520], 0.072, 0.034, 0.700, 0.050),
        (Side(PELVIS), [0.096, 0.575, -0.220], [0.104, 0.490, -0.275], 0.024, 0.026, 0.600, 0.080),
        (Hind(2), [0.116, 0.320, -0.520], [0.114, 0.250, -0.582], 0.018, 0.017, 0.800, 0.022),
        (Hind(3), [0.114, 0.248, -0.580], [0.113, 0.190, -0.570], 0.021, 0.018, 0.900, 0.016),
    ];
    // What was measured on the photograph is coat: the skin lies deeper.
    let back = BOAR_BACK.map(|[y, z]| [y - 0.012 - 0.014 * smooth(0.22, -0.22, z), z]);
    all.splice(4..4, ridge(&back, 0.58));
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
        (0.907, 0.280, CHEST),
        (0.893, 0.100, CHEST),
        (0.893, -0.080, LOIN),
        (0.913, -0.260, LOIN),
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

/// What shows through the skin of a pig, or of a boar's shorter back.
pub(crate) fn ridges(boar: bool) -> Vec<Ridge> {
    let l = |points: &[[f32; 2]], high: f32, wide: f32| {
        let near = |&[y, z]: &[f32; 2]| {
            [
                y,
                if boar {
                    z.max(0.1) + 0.80 * (z.min(0.1) - 0.1)
                } else {
                    z
                },
            ]
        };
        (points.iter().map(near).collect::<Vec<_>>(), high, wide)
    };
    let mut all = vec![
        // Behind and before the shoulder.
        l(
            &[[0.700, 0.130], [0.560, 0.120], [0.430, 0.175]],
            -8.0,
            0.030,
        ),
        l(
            &[[0.700, 0.370], [0.580, 0.430], [0.480, 0.440]],
            if boar { -5.0 } else { -2.0 },
            0.026,
        ),
        // The hollow before the ham, and the fold that runs into the belly.
        l(
            &[[0.735, -0.250], [0.570, -0.235], [0.420, -0.205]],
            if boar { -5.0 } else { -7.0 },
            0.046,
        ),
        l(
            &[[0.540, -0.265], [0.440, -0.245], [0.390, -0.190]],
            if boar { 3.5 } else { 1.0 },
            0.040,
        ),
        // Between the muscles of the ham.
        l(
            &[[0.620, -0.490], [0.440, -0.480], [0.340, -0.490]],
            -3.5,
            0.020,
        ),
        // Before the cord of the hock, and before the tendons.
        l(&[[0.320, -0.505], [0.245, -0.558]], -4.0, 0.008),
        l(&[[0.190, -0.553], [0.110, -0.545]], -2.5, 0.005),
        l(&[[0.180, 0.292], [0.110, 0.290]], -2.5, 0.005),
    ];
    if boar {
        all.push(l(&[[0.540, 0.300], [0.420, 0.290]], -4.0, 0.016));
    } else {
        all.extend(creases());
        // Skin wrinkles over the bending joints: elbow, wrist and hock.
        for (i, y) in [0.262, 0.246, 0.231, 0.217].into_iter().enumerate() {
            let slant = 0.004 * (i % 2) as f32;
            all.push(l(
                &[[y, 0.262], [y - slant, 0.298], [y + 0.004, 0.336]],
                -1.8,
                0.0045,
            ));
        }
        for i in 0..3 {
            let y = 0.425 - 0.017 * i as f32;
            all.push(l(
                &[[y, 0.205], [y - 0.008, 0.245], [y - 0.022, 0.280]],
                -2.4,
                0.0065,
            ));
            let y = 0.290 - 0.015 * i as f32;
            all.push(l(
                &[[y, -0.490], [y - 0.004, -0.520], [y - 0.012, -0.548]],
                -1.6,
                0.0045,
            ));
        }
    }
    all
}

const FORELEG: [[f32; 5]; 8] = [
    [0.128, 0.375, 0.288, 0.050, 0.60],
    [0.139, 0.285, 0.292, 0.040, 0.84],
    [0.149, 0.220, 0.299, 0.035, 0.94],
    [0.146, 0.180, 0.303, 0.035, 1.00],
    [0.144, 0.130, 0.300, 0.028, 1.00],
    [0.143, 0.096, 0.298, 0.0265, 1.04],
    [0.143, 0.070, 0.306, 0.0250, 1.08],
    [0.143, 0.052, 0.320, 0.0240, 1.16],
];

const HINDLEG: [[f32; 5]; 8] = [
    [0.114, 0.405, -0.410, 0.062, 0.62],
    [0.128, 0.330, -0.470, 0.050, 0.72],
    [0.144, 0.268, -0.525, 0.041, 0.78],
    [0.142, 0.222, -0.555, 0.037, 0.88],
    [0.140, 0.155, -0.548, 0.028, 0.98],
    [0.140, 0.106, -0.540, 0.0265, 1.04],
    [0.140, 0.075, -0.528, 0.0250, 1.08],
    [0.140, 0.052, -0.512, 0.0240, 1.16],
];

/// The upper half of a sow's legs: straighter down out of the shoulder and the
/// ham.
const SOW_FORE: [[f32; 5]; 4] = [
    [0.154, 0.375, 0.300, 0.060, 0.76],
    [0.153, 0.290, 0.297, 0.050, 0.86],
    [0.149, 0.225, 0.300, 0.040, 0.95],
    [0.146, 0.180, 0.303, 0.037, 1.00],
];
const SOW_HIND: [[f32; 5]; 4] = [
    [0.152, 0.420, -0.455, 0.072, 0.74],
    [0.148, 0.340, -0.505, 0.056, 0.80],
    [0.145, 0.270, -0.540, 0.046, 0.84],
    [0.142, 0.215, -0.555, 0.040, 0.92],
];

impl Sheet {
    /// A boar is short behind the shoulders, as laid over a photograph.
    fn shorten(&mut self) {
        let near = |p: &mut [f32; 3]| p[2] = p[2].max(0.1) + 0.80 * (p[2].min(0.1) - 0.1);
        for p in self
            .spine
            .iter_mut()
            .chain(&mut self.tail)
            .chain(&mut self.hind)
        {
            near(p);
        }
        near(&mut self.rump);
        for (_, a, b, ..) in &mut self.flesh {
            near(a);
            near(b);
        }
        for p in &mut self.lines[1] {
            p[2] = 0.1 + 0.80 * (p[2] - 0.1);
        }
        for l in &mut self.locks {
            l.root.z = l.root.z.max(0.1) + 0.80 * (l.root.z.min(0.1) - 0.1);
        }
    }
}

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
        let leg = |mut l: [[f32; 5]; 8], sow: [[f32; 5]; 4]| {
            if !wild {
                l[..4].copy_from_slice(&sow);
            }
            l.map(|[x, y, z, r, k]| [x * w, y, z, r * (1.25 - 0.25 * boar), k])
                .to_vec()
        };
        let skull = if wild {
            Skull {
                big: 0.00114 * 1.34,
                nose: [0.470, 0.975],
                lean: 0.42,
                ..SOW_SKULL
            }
        } else {
            SOW_SKULL
        };
        let mut flesh = if wild {
            wild_boar(straight())
        } else {
            sow(curl())
        };
        flesh.extend(skull.place(&head(long, wild)));
        if !wild {
            flesh.extend(skull.place(&fat().map(|(_, row)| row)));
        }
        let mut sheet = Sheet {
            name,
            sight: if wild {
                AnimalEye::Boar
            } else {
                AnimalEye::Pig
            },
            coat: Coat {
                kind,
                bull: false,
                poll: [far([0.0, -275.0, 0.0])[1], 130.0],
                nose: [30.0, 38.0],
            },
            skull,
            spine: [
                [0.0, 0.700 + 0.065 * boar, -0.340],
                [0.0, 0.700 + 0.065 * boar, 0.020],
                [0.0, 0.625 + 0.050 * boar, 0.470],
                [0.0, 0.625 + 0.050 * boar, 0.600],
            ],
            rump: [0.0, 0.680, -0.560],
            tail: if wild {
                [[0.0, 0.660, -0.640], [0.0, 0.380, -0.735]]
            } else {
                [[0.0, 0.690, -0.630], [0.0, 0.660, -0.760]]
            },
            // Joints as far apart as Teichert's measures of 20 skeletons put them
            // at this height: arm 217, forearm 167, thigh 241, shin 224 mm.
            fore: [
                [0.070 * w, 0.775, 0.200],
                [0.150 * w, 0.520, 0.400],
                [0.162 * w, 0.375, 0.270],
                [0.146 * w, 0.190, 0.302],
                [0.143 * w, 0.098, 0.299],
                [0.143 * w, 0.000, 0.362],
            ],
            hind: [
                [0.100 * w, 0.600, -0.530],
                [0.160 * w, 0.430, -0.390],
                [0.142 * w, 0.236, -0.552],
                [0.140 * w, 0.110, -0.541],
                [0.140 * w, 0.000, -0.470],
            ],
            flesh,
            lines: [leg(FORELEG, SOW_FORE), leg(HINDLEG, SOW_HIND)],
            joints: [[2.7, 5.0]; 2],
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
            nose: [0.0, if wild { 19.0 } else { 30.0 }, 38.0],
            ear: if wild {
                [far([64.0, -214.0, 150.0]), far([106.0, -230.0, 230.0])]
            } else if lop {
                [[62.0, -226.0, 180.0], [118.0, -96.0, 128.0]]
            } else {
                [[84.0, -200.0, 122.0], [64.0, -188.0, 284.0]]
            },
            muzzle: Muzzle::Disc(
                if wild {
                    [15.0, 0.0, 46.0]
                } else {
                    [16.0, 26.0, 20.0]
                },
                9.2,
            ),
            lips: (
                [
                    if wild {
                        [0.0, -52.0, 6.0]
                    } else {
                        [0.0, -42.0, -6.0]
                    },
                    if wild {
                        far([0.0, -118.0, 30.0])
                    } else {
                        [0.0, -70.0, -14.0]
                    },
                ],
                if wild {
                    [2.2, 6.0, 7.0]
                } else {
                    [0.7, 0.0, 0.0]
                },
            ),
            eye: far([18.0, -150.0, 106.0]),
            mouth: [0.0, 20.0, 0.0],
            whiskers: ([0.0, -40.0, 10.0], 0.0),
            horn: if wild {
                // The tusks of the lower jaw, bent up outside the lip.
                vec![
                    ([35.0, -46.0, 13.0], 7.0),
                    ([43.0, -43.0, 21.0], 5.4),
                    ([47.0, -44.0, 30.0], 4.2),
                    ([48.0, -48.0, 38.0], 2.7),
                    ([47.0, -52.0, 45.0], 0.9),
                ]
            } else {
                Vec::new()
            },
            ear_cup: [
                if wild { 0.42 } else { 0.238 },
                if wild { 1.75 } else { 1.45 },
            ],
            eye_radius: if wild { 0.0156 } else { 0.0170 },
            deep: if wild { 0.54 } else { 0.68 },
            gaze: [0.80, 0.10, 0.60],
            mass: if wild { 123.0 } else { 210.0 },
            lean: if wild { 0.22 } else { 0.11 },
            ribs: 14,
            locks: if wild { bristles(seed) } else { Vec::new() },
            easy: [0.06, 0.04, 0.0],
            high: [-0.10, -0.06, 0.05],
            graze: [if wild { 0.95 } else { 0.80 }, 0.40, -0.90],
            bow: if wild { 0.38 } else { 0.35 },
            flag: 0.4,
            gaits: gaits(1.0, 0.88),
            size: 1.0,
        };
        if wild {
            sheet.shorten();
        }
        Self::cloven(seed, sheet)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A litre inside the skin is a kilogram.
    #[test]
    fn a_boar_weighs_what_boars_weigh() {
        let plan = Plan::boar(4);
        let cell = 0.02;
        let mut inside = 0u32;
        for z in -45..65 {
            for y in 0..55 {
                for x in 0..15 {
                    let p = vec3(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5) * cell;
                    inside += u32::from(plan.outside(p) < 0.0);
                }
            }
        }
        let kg = 2.0 * inside as f32 * cell.powi(3) * 1000.0;
        assert!((105.0..145.0).contains(&kg), "{kg} kg");
    }
}
