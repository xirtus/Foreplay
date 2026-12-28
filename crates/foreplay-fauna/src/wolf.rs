//! The grey wolf: eighty centimetres at the shoulder, on its toes, made to
//! trot all night.

use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Gait, Plan, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use foreplay_eyes::AnimalEye;

#[rustfmt::skip]
const FLESH: &[Row] = &[
    // One line from the breast to the rump: a deep narrow chest, a tucked waist.
    (Mid(CHEST), [0.0, 0.622, 0.345], [0.0, 0.598, 0.200], 0.122, 0.176, 0.74, 0.05),
    (Mid(CHEST), [0.0, 0.598, 0.200], [0.0, 0.596, 0.030], 0.176, 0.174, 0.72, 0.008),
    (Mid(LOIN), [0.0, 0.596, 0.030], [0.0, 0.608, -0.170], 0.174, 0.154, 0.78, 0.008),
    (Mid(PELVIS), [0.0, 0.608, -0.170], [0.0, 0.640, -0.330], 0.154, 0.122, 0.86, 0.008),
    (Mid(PELVIS), [0.0, 0.640, -0.330], [0.0, 0.645, -0.430], 0.122, 0.082, 0.98, 0.008),
    // The groin, so that belly and thighs are one.
    (Mid(PELVIS), [0.0, 0.530, -0.120], [0.0, 0.500, -0.290], 0.070, 0.072, 1.30, 0.07),
    // Withers and the ridge of the back, level.
    (Mid(CHEST), [0.0, 0.700, 0.200], [0.0, 0.694, 0.000], 0.074, 0.074, 0.95, 0.06),
    (Mid(LOIN), [0.0, 0.694, 0.000], [0.0, 0.692, -0.300], 0.074, 0.068, 1.20, 0.05),
    // The brush hangs to the hocks.
    (Mid(TAIL), [0.0, 0.680, -0.455], [0.0, 0.540, -0.530], 0.040, 0.057, 1.00, 0.06),
    (Mid(TAIL), [0.0, 0.540, -0.530], [0.0, 0.380, -0.562], 0.057, 0.050, 1.00, 0.004),
    (Mid(TAIL), [0.0, 0.380, -0.562], [0.0, 0.235, -0.572], 0.050, 0.014, 1.00, 0.004),
    // A thick ruff, as wide as the head.
    (Mid(CHEST), [0.0, 0.640, 0.220], [0.0, 0.690, 0.330], 0.158, 0.144, 0.80, 0.03),
    (Mid(NECK), [0.0, 0.690, 0.330], [0.0, 0.762, 0.430], 0.144, 0.112, 0.88, 0.010),
    (Mid(NAPE), [0.0, 0.762, 0.430], [0.0, 0.826, 0.540], 0.112, 0.074, 0.95, 0.010),
    // The throat comes down from under the jaw.
    (Mid(NAPE), [0.0, 0.7760, 0.5650], [0.0, 0.7433, 0.4469], 0.046, 0.080, 1.1, 0.04),
    // Long straight legs, close together under a narrow chest.
    (Fore(0), [0.052, 0.700, 0.170], [0.074, 0.580, 0.260], 0.080, 0.078, 0.62, 0.11),
    (Fore(0), [0.066, 0.620, 0.150], [0.082, 0.470, 0.195], 0.080, 0.064, 0.66, 0.10),
    (Fore(1), [0.076, 0.560, 0.250], [0.084, 0.430, 0.200], 0.070, 0.056, 0.76, 0.09),
    (Fore(2), [0.084, 0.440, 0.195], [0.080, 0.310, 0.215], 0.052, 0.036, 0.84, 0.03),
    (Fore(2), [0.080, 0.310, 0.215], [0.077, 0.175, 0.232], 0.036, 0.029, 0.90, 0.004),
    (Fore(3), [0.077, 0.175, 0.232], [0.076, 0.050, 0.255], 0.029, 0.027, 1.00, 0.006),
    (Hind(1), [0.046, 0.620, -0.345], [0.066, 0.480, -0.300], 0.126, 0.080, 0.58, 0.10),
    (Hind(1), [0.054, 0.560, -0.400], [0.074, 0.430, -0.365], 0.088, 0.066, 0.62, 0.05),
    // The fold of the flank, from the belly to the knee.
    (Hind(1), [0.040, 0.560, -0.190], [0.064, 0.460, -0.270], 0.050, 0.050, 0.62, 0.10),
    (Hind(2), [0.076, 0.440, -0.300], [0.081, 0.315, -0.395], 0.066, 0.043, 0.70, 0.06),
    (Hind(2), [0.082, 0.315, -0.395], [0.080, 0.215, -0.462], 0.043, 0.030, 0.84, 0.004),
    (Hind(2), [0.083, 0.350, -0.440], [0.080, 0.225, -0.492], 0.018, 0.016, 0.80, 0.04),
    (Hind(3), [0.080, 0.222, -0.482], [0.078, 0.120, -0.452], 0.027, 0.025, 0.90, 0.02),
    (Hind(3), [0.080, 0.215, -0.464], [0.078, 0.050, -0.425], 0.029, 0.026, 1.00, 0.006),
];

/// The lean wolf without its coat, in metres of a female. The leg bones are as long
/// as on thirty-one grown males measured in Ontario: upper arm 225, elbow to
/// wrist 260 with the elbow's point, thigh 251, shin 242 and heel to toes 175
/// millimetres, 40 centimetres round the neck and 66 round the chest at 38 kg
/// (Wiwchar and Mallory 2012, Rangifer special issue 20). How the joints are
/// bent, and how the muscles lie, is read off a dog's skeleton and muscles from
/// the side (Ellenberger, Baum, Dittrich and Muench, plates 2 and 3).
#[rustfmt::skip]
pub(crate) const BARE: &[Row] = &[
    // Ribs like a keel, deep and narrow, and a belly drawn up behind them.
    (Mid(CHEST), [0.0, 0.630, 0.335], [0.0, 0.600, 0.250], 0.071, 0.114, 0.60, 0.02),
    (Mid(CHEST), [0.0, 0.600, 0.250], [0.0, 0.587, 0.140], 0.114, 0.130, 0.54, 0.01),
    (Mid(CHEST), [0.0, 0.587, 0.140], [0.0, 0.585, 0.010], 0.130, 0.128, 0.58, 0.01),
    (Mid(LOIN), [0.0, 0.585, 0.010], [0.0, 0.605, -0.120], 0.133, 0.113, 0.64, 0.01),
    (Mid(LOIN), [0.0, 0.605, -0.120], [0.0, 0.632, -0.240], 0.113, 0.089, 0.72, 0.01),
    (Mid(PELVIS), [0.0, 0.632, -0.240], [0.0, 0.650, -0.330], 0.089, 0.076, 0.86, 0.01),
    (Mid(PELVIS), [0.0, 0.650, -0.330], [0.0, 0.655, -0.425], 0.076, 0.052, 1.00, 0.01),
    // The long muscles beside the spine.
    (Side(CHEST), [0.020, 0.690, 0.170], [0.026, 0.688, 0.000], 0.020, 0.028, 1.00, 0.03),
    (Side(LOIN), [0.026, 0.688, 0.000], [0.028, 0.692, -0.270], 0.029, 0.029, 1.00, 0.03),
    // The tail hangs to the hocks; what is thick on it is hair.
    (Mid(TAIL), [0.0, 0.668, -0.445], [0.0, 0.540, -0.505], 0.024, 0.017, 1.00, 0.03),
    (Mid(TAIL), [0.0, 0.540, -0.505], [0.0, 0.400, -0.535], 0.017, 0.012, 1.00, 0.004),
    (Mid(TAIL), [0.0, 0.400, -0.535], [0.0, 0.285, -0.550], 0.012, 0.006, 1.00, 0.004),
    // The neck, deeper than broad.
    (Mid(CHEST), [0.0, 0.654, 0.270], [0.0, 0.704, 0.350], 0.092, 0.080, 0.66, 0.03),
    (Mid(NECK), [0.0, 0.704, 0.350], [0.0, 0.772, 0.440], 0.070, 0.062, 0.74, 0.02),
    (Mid(NAPE), [0.0, 0.772, 0.440], [0.0, 0.842, 0.535], 0.060, 0.054, 0.85, 0.02),
    // Windpipe and gullet, from under the jaw to the breast.
    (Mid(NAPE), [0.0, 0.752, 0.575], [0.0, 0.730, 0.470], 0.031, 0.041, 0.95, 0.04),
    (Mid(NECK), [0.0, 0.730, 0.470], [0.0, 0.660, 0.370], 0.042, 0.049, 0.85, 0.04),
    // From the withers up the nape.
    (Mid(CHEST), [0.0, 0.712, 0.080], [0.0, 0.742, 0.270], 0.018, 0.026, 0.90, 0.05),
    (Mid(NAPE), [0.0, 0.742, 0.270], [0.0, 0.850, 0.460], 0.022, 0.022, 0.90, 0.05),
    // Shoulder, the triceps behind it, upper arm, forearm.
    (Fore(0), [0.044, 0.690, 0.200], [0.060, 0.565, 0.275], 0.041, 0.046, 0.62, 0.05),
    (Fore(0), [0.054, 0.615, 0.165], [0.068, 0.405, 0.165], 0.051, 0.030, 0.60, 0.05),
    (Fore(1), [0.062, 0.555, 0.275], [0.070, 0.385, 0.200], 0.039, 0.031, 0.75, 0.04),
    (Fore(2), [0.071, 0.388, 0.178], [0.069, 0.270, 0.198], 0.031, 0.021, 0.80, 0.02),
    (Fore(2), [0.069, 0.270, 0.198], [0.068, 0.150, 0.215], 0.021, 0.015, 0.90, 0.004),
    (Fore(3), [0.068, 0.150, 0.215], [0.066, 0.045, 0.240], 0.017, 0.017, 1.10, 0.006),
    // Thigh, the muscles behind it that fan out over the shin, and the shin.
    (Hind(1), [0.040, 0.640, -0.325], [0.070, 0.440, -0.290], 0.074, 0.046, 0.56, 0.06),
    (Hind(1), [0.042, 0.610, -0.405], [0.066, 0.430, -0.355], 0.050, 0.039, 0.62, 0.05),
    (Hind(1), [0.040, 0.560, -0.200], [0.066, 0.430, -0.268], 0.026, 0.025, 0.62, 0.07),
    (Hind(2), [0.068, 0.440, -0.352], [0.072, 0.290, -0.378], 0.037, 0.020, 0.58, 0.05),
    (Hind(2), [0.076, 0.390, -0.292], [0.072, 0.285, -0.355], 0.035, 0.023, 0.70, 0.04),
    (Hind(2), [0.072, 0.285, -0.355], [0.070, 0.190, -0.412], 0.023, 0.013, 0.84, 0.004),
    (Hind(2), [0.072, 0.300, -0.390], [0.070, 0.218, -0.440], 0.011, 0.009, 0.80, 0.03),
    (Hind(3), [0.070, 0.214, -0.436], [0.069, 0.120, -0.407], 0.012, 0.013, 0.95, 0.02),
    (Hind(3), [0.070, 0.185, -0.415], [0.068, 0.045, -0.385], 0.016, 0.016, 1.05, 0.006),
];


/// The head, drawn on a skull: in its own millimetres, out from the middle,
/// ahead of the front teeth and up from the line of the teeth. The places are
/// those of male wolves 235 mm long from the teeth to the back of the head,
/// 135 mm across the cheekbones, 48 mm across the canines, 60 mm across the
/// brows and with 39 mm between the first molar and the orbit (means of Arctic
/// wolves, Krizan 2005, Government of Nunavut), with flesh and lips laid on.
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: 0.00112,
    tip: [8.0, 31.0],
    nose: [0.7698, 0.7914],
    lean: 0.0698,
    rows: &[
    // The brain case under the temple muscles, and the crest along it.
    (Mid(HEAD), [0.0, -215.0, 66.0], [0.0, -165.0, 70.0], 38.0, 36.0, 1.22, 30.0),
    (Mid(HEAD), [0.0, -222.0, 95.0], [0.0, -168.0, 90.0], 21.0, 20.0, 2.00, 26.0),
    // The forehead, broad and a little hollow along the middle, and the brows
    // that stand out over the eyes.
    (Mid(HEAD), [0.0, -166.0, 84.0], [0.0, -136.0, 73.0], 27.0, 22.0, 1.55, 24.0),
    (Side(HEAD), [24.0, -125.0, 75.0], [46.0, -148.0, 81.5], 9.5, 11.5, 1.0, 20.0),
    // The bridge of the muzzle: flat on top, from the stop to the nose.
    (Mid(HEAD), [0.0, -122.0, 54.0], [0.0, -20.0, 28.0], 18.0, 13.0, 1.75, 14.0),
    // The upper jaw, deep and blunt, that widens under the eyes.
    (Mid(HEAD), [0.0, -110.0, 30.0], [0.0, -24.0, 14.0], 29.0, 22.0, 1.45, 14.0),
    // Lips that hang a little, full where the whiskers grow.
    (Side(HEAD), [16.5, -13.0, 9.0], [28.0, -58.0, 5.0], 15.5, 18.0, 1.0, 12.0),
    (Side(HEAD), [28.0, -58.0, 5.0], [38.0, -118.0, 6.0], 18.0, 21.0, 1.0, 12.0),
    // The loose fold of the upper lip before the corner of the mouth.
    (Side(HEAD), [31.0, -66.0, -5.0], [37.0, -92.0, -7.0], 12.5, 13.5, 1.0, 9.0),
    // Lower jaw: the chin, the body and its angle.
    (Mid(HEAD), [0.0, -23.0, -13.5], [0.0, -92.0, -24.0], 12.5, 19.0, 1.75, 5.0),
    (Side(HEAD), [20.0, -84.0, -20.0], [38.0, -152.0, -14.0], 15.0, 22.0, 1.0, 22.0),
    // Cheekbones from under the eye to the ear, and the muscle that shuts the
    // jaw, which fills the cheek between them.
    (Side(HEAD), [43.0, -116.0, 27.0], [62.0, -152.0, 36.0], 11.0, 15.0, 1.0, 26.0),
    (Side(HEAD), [52.0, -174.0, 24.0], [46.0, -138.0, 0.0], 28.0, 25.0, 0.95, 24.0),
    // The fur that makes the head as broad as it looks: over the temples to
    // the ears, on the cheeks, and the ruff that hangs from them. A wolf's head
    // is 200 mm wide at the eyes and 240 mm at the cheeks, twice its skull
    // (from thirteen photographs, solved for one shape).
    (Side(HEAD), [45.0, -184.0, 78.0], [57.0, -222.0, 78.0], 31.0, 36.0, 1.0, 26.0),
    (Side(HEAD), [60.0, -180.0, 38.0], [74.0, -224.0, 40.0], 31.0, 42.0, 1.0, 26.0),
    (Side(HEAD), [50.0, -172.0, -6.0], [68.0, -222.0, -10.0], 26.0, 40.0, 1.0, 26.0),
    (Mid(HEAD), [0.0, -120.0, -24.0], [0.0, -178.0, -36.0], 20.0, 36.0, 1.25, 26.0),
    // The nose, broader than it is high.
    (Mid(HEAD), [0.0, -16.0, 31.0], [0.0, -3.5, 29.5], 9.0, 8.0, 2.20, 9.0),
    (Mid(HEAD), [0.0, -12.0, 21.0], [0.0, -5.0, 20.5], 8.8, 7.6, 1.75, 6.0),
    ],
};

/// What makes the male one: his skull is 7% longer than hers and broader for
/// its length, 8% across muzzle and cheekbones and 10% across the brows and
/// between the eyes, with a jaw 9% deeper (Okarma and Buchalczyk 1993, 89 males
/// and 60 females). The eyes are as large as hers, so they look smaller. The
/// length is in `size`, the rest is here, in millimetres of her skull.
#[rustfmt::skip]
pub(crate) const MALE: Skull = Skull {
    big: 0.00112,
    tip: [8.0, 31.0],
    nose: [0.7698, 0.7914],
    lean: 0.0698,
    rows: &[
    // The brain case under the temple muscles, and the crest along it.
    (Mid(HEAD), [0.0, -215.0, 66.0], [0.0, -165.0, 70.0], 38.0, 36.0, 1.22, 30.0),
    (Mid(HEAD), [0.0, -222.0, 91.0], [0.0, -168.0, 89.0], 20.0, 20.0, 2.45, 26.0),
    // The forehead, broad and a little hollow along the middle, and the brows
    // that stand out over the eyes.
    (Mid(HEAD), [0.0, -166.0, 85.0], [0.0, -136.0, 74.0], 28.0, 23.0, 1.68, 24.0),
    (Side(HEAD), [26.0, -125.0, 75.5], [50.0, -148.0, 82.5], 10.5, 13.0, 1.0, 20.0),
    // It stands ahead of the eyes, as the frontal bone does (a skull in a
    // scanner, laid inside a head from the side), and slopes to the bridge.
    (Mid(HEAD), [0.0, -166.0, 97.0], [0.0, -119.0, 85.0], 28.0, 22.0, 1.12, 16.0),
    (Mid(HEAD), [0.0, -120.0, 78.0], [0.0, -90.0, 57.0], 21.0, 15.0, 1.10, 16.0),
    // The bridge of the muzzle: flat on top, from the stop to the nose.
    (Mid(HEAD), [0.0, -122.0, 54.5], [0.0, -20.0, 25.5], 18.0, 13.2, 1.70, 14.0),
    // Over the middle of the nasal bones the projected 037_C_WOLF
    // profile rises above that straight line. Blend into it at both ends.
    (Mid(HEAD), [0.0, -48.0, 39.0], [0.0, -71.0, 46.0], 14.5, 14.5, 1.26, 8.0),
    // The upper jaw, deep and blunt, that widens under the eyes.
    (Mid(HEAD), [0.0, -110.0, 30.0], [0.0, -24.0, 14.0], 28.0, 25.0, 1.30, 12.0),
    // Lips that hang a little, full where the whiskers grow.
    (Side(HEAD), [20.5, -20.0, 6.0], [31.0, -58.0, 1.0], 16.6, 18.2, 1.0, 10.0),
    (Side(HEAD), [31.0, -58.0, 1.0], [36.5, -118.0, 3.5], 18.0, 19.0, 1.0, 10.0),
    // The loose fold of the upper lip before the corner of the mouth.
    (Side(HEAD), [32.0, -62.0, -9.5], [34.0, -90.0, -13.5], 13.0, 13.4, 1.0, 8.0),
    // Lower jaw: the chin, the body and its angle.
    // The chin slopes back under the incisors of 037_C_WOLF. Keep its
    // front behind the upper lip and carry the underside back in one arc.
    // These are skin rows before drawn(), not measurements of the bone.
    (Mid(HEAD), [0.0, -12.5, -12.5], [0.0, -32.0, -22.5], 7.0, 18.0, 1.50, 4.0),
    (Mid(HEAD), [0.0, -34.0, -24.0], [0.0, -58.0, -34.5], 25.5, 19.5, 1.04, 9.0),
    // The upper lip hangs over it in front.
    (Mid(HEAD), [0.0, -11.0, -3.0], [0.0, -28.0, -4.0], 9.0, 12.0, 1.80, 5.0),
    (Mid(HEAD), [0.0, -58.0, -34.5], [0.0, -94.0, -36.0], 19.0, 23.0, 1.22, 2.0),
    (Side(HEAD), [19.0, -84.0, -27.0], [36.0, -166.0, -25.0], 14.0, 22.0, 1.0, 12.0),
    // The muscle that shuts the jaw: a round cushion behind the mouth, from the
    // cheekbone down to the angle of the jaw.
    (Side(HEAD), [47.0, -146.0, 4.0], [48.0, -176.0, -22.0], 20.0, 26.0, 1.0, 14.0),
    // Cheekbones from under the eye to the ear, and the muscle that shuts the
    // jaw, which fills the cheek between them.
    (Side(HEAD), [42.0, -117.0, 32.0], [64.0, -154.0, 37.0], 11.0, 15.0, 1.0, 22.0),
    // Full under the eye, down to the side of the bridge.
    (Side(HEAD), [25.0, -104.0, 42.0], [38.0, -126.0, 45.0], 9.0, 9.0, 1.0, 14.0),
    (Side(HEAD), [54.0, -186.0, 24.0], [46.0, -168.0, 0.0], 28.0, 20.0, 0.95, 14.0),
    // The fur that makes the head as broad as it looks: over the temples to
    // the ears, on the cheeks, and the ruff that hangs from them. A wolf's head
    // is 200 mm wide at the eyes and 240 mm at the cheeks, twice its skull
    // (from thirteen photographs, solved for one shape).
    (Side(HEAD), [48.0, -184.0, 78.0], [61.0, -222.0, 78.0], 32.0, 38.0, 1.0, 26.0),
    (Side(HEAD), [64.0, -180.0, 36.0], [80.0, -226.0, 34.0], 33.0, 46.0, 1.0, 28.0),
    (Side(HEAD), [54.0, -194.0, -8.0], [70.0, -228.0, -14.0], 28.0, 42.0, 1.0, 20.0),
    (Mid(HEAD), [0.0, -102.0, -33.0], [0.0, -178.0, -46.0], 17.0, 34.0, 1.30, 18.0),
    // From the root of the muzzle to the cheek, so that no pit is between them.
    (Side(HEAD), [35.0, -126.0, 17.0], [48.0, -162.0, 14.0], 14.5, 21.0, 1.0, 16.0),
    // Fur under the cheeks, that fills the way down to the throat.
    (Side(HEAD), [42.0, -182.0, -32.0], [53.0, -212.0, -54.0], 25.0, 32.0, 1.0, 28.0),
    (Mid(HEAD), [0.0, -158.0, -50.0], [0.0, -205.0, -72.0], 24.0, 36.0, 1.90, 26.0),
    // And the long fur of the throat, that hangs from behind the jaw and
    // stands a hand's breadth in front of the muscles of the neck.
    (Mid(HEAD), [0.0, -140.0, -54.0], [0.0, -196.0, -100.0], 27.0, 52.0, 1.10, 40.0),
    // It fills the corner between the jaw and the cheek, without a cleft.
    (Side(HEAD), [26.0, -106.0, -34.0], [42.0, -166.0, -62.0], 20.0, 38.0, 1.0, 34.0),
    (Side(HEAD), [22.0, -110.0, -56.0], [46.0, -168.0, -92.0], 21.0, 46.0, 1.0, 38.0),
    // The nose, broader than it is high.
    (Mid(HEAD), [0.0, -16.0, 26.0], [0.0, -3.5, 24.5], 9.2, 8.4, 2.55, 9.0),
    (Mid(HEAD), [0.0, -12.0, 14.5], [0.0, -5.0, 14.0], 9.4, 8.2, 1.60, 8.0),
    // The wings of the nostrils.
    (Side(HEAD), [15.0, -15.0, 18.0], [14.4, -5.5, 15.8], 5.0, 4.4, 1.0, 5.0),
    ],
};

/// How far his muzzle is drawn out, in millimetres of the skull, and by how
/// much it comes up: from the stop to the nose. A front view cannot tell a long
/// level snout from a short one that hangs, so it was laid over a wolf in true
/// profile: nose to eye is 1.9 times eye to eye, and the bridge runs level.
const DRAWN: [f32; 5] = [-112.0, 98.0, 38.0, 15.5, 0.08];

/// Where a place `[out, ahead, up]` of a short muzzle lies on his.
fn drawn([out, ahead, up]: [f32; 3]) -> [f32; 3] {
    let [from, over, long, rise, more] = DRAWN;
    let t = ((ahead - from) / over).clamp(0.0, 1.0);
    [out, ahead + long * t, up + t * (rise + more * up.max(0.0))]
}

/// And back: the coat is laid out on the short one.
pub(crate) fn undrawn(q: bevy_math::Vec3) -> bevy_math::Vec3 {
    let [from, over, long, rise, more] = DRAWN;
    let m = MALE.mm(q);
    let far = m.z - from;
    let t = (far / (over + long)).clamp(0.0, 1.0);
    let up = m.y - rise * t;
    let up = if up > 0.0 { up / (1.0 + more * t) } else { up };
    MALE.at([m.x, m.z - long * t, up]).into()
}

/// Where the coat paints the line between the lips, so far along the muzzle.
pub(crate) fn lip(z: f32, male: bool) -> bevy_math::Vec3 {
    use crate::coat::Skin;
    let p = [0.0, z, Skin::lip_line(z) - if male { Skin::male_lip_drop(z) } else { 0.0 }];
    if male { MALE.at(drawn(p)) } else { SKULL.at(p) }.into()
}

/// A place on the male's skull, where he carries it.
pub(crate) fn in_him(p: [f32; 3]) -> bevy_math::Vec3 {
    MALE.at(drawn(p)).into()
}

/// His mane: more on neck and breast than the sheet both share.
#[rustfmt::skip]
const MANE: &[Row] = &[
    (Mid(NAPE), [0.0, 0.668, 0.500], [0.0, 0.655, 0.400], 0.088, 0.122, 1.05, 0.10),
    (Mid(CHEST), [0.0, 0.625, 0.240], [0.0, 0.680, 0.345], 0.170, 0.160, 0.74, 0.05),
    (Mid(NECK), [0.0, 0.680, 0.330], [0.0, 0.752, 0.425], 0.160, 0.122, 0.83, 0.02),
    (Mid(NAPE), [0.0, 0.752, 0.425], [0.0, 0.815, 0.515], 0.124, 0.080, 1.00, 0.02),
];

impl Plan {
    /// A grey wolf, from nearly white to nearly black: the female.
    pub fn wolf(seed: u64) -> Self {
        Self::wolf_female(seed)
    }

    /// The female, with the slimmer muzzle and the finer head.
    pub fn wolf_female(seed: u64) -> Self {
        Self::either_wolf(seed, false)
    }

    /// The male: larger, broader across brows and muzzle, with a mane.
    pub fn wolf_male(seed: u64) -> Self {
        Self::either_wolf(seed, true)
    }

    /// A lean wolf on measured bones, its weight that of real ones: what is
    /// thick on it is hair, held up by wool. The other two are drawn fuller.
    pub fn wolf_lean(seed: u64, male: bool) -> Self {
        let mut plan = Self::pawed(seed, lean(male));
        plan.skin.lean = true;
        plan
    }

    fn either_wolf(seed: u64, male: bool) -> Self {
        Self::pawed(seed, sheet(male))
    }
}

/// Lumps of the male's head that stand for fur, and what is under them.
#[rustfmt::skip]
const THIN: &[(Row, Row)] = &[
    ((Side(HEAD), [42.0, -182.0, -32.0], [53.0, -212.0, -54.0], 25.0, 32.0, 1.0, 28.0),
     (Side(HEAD), [42.0, -182.0, -26.0], [48.0, -212.0, -34.0], 23.0, 28.0, 1.0, 28.0)),
    ((Mid(HEAD), [0.0, -158.0, -50.0], [0.0, -205.0, -72.0], 24.0, 36.0, 1.90, 26.0),
     (Mid(HEAD), [0.0, -158.0, -40.0], [0.0, -205.0, -44.0], 20.0, 28.0, 1.70, 26.0)),
    ((Mid(HEAD), [0.0, -140.0, -54.0], [0.0, -196.0, -100.0], 27.0, 52.0, 1.10, 40.0),
     (Mid(HEAD), [0.0, -140.0, -44.0], [0.0, -196.0, -54.0], 23.0, 34.0, 1.10, 40.0)),
    ((Side(HEAD), [26.0, -106.0, -34.0], [42.0, -166.0, -62.0], 20.0, 38.0, 1.0, 34.0),
     (Side(HEAD), [26.0, -106.0, -32.0], [42.0, -166.0, -40.0], 18.5, 28.0, 1.0, 34.0)),
    ((Side(HEAD), [22.0, -110.0, -56.0], [46.0, -168.0, -92.0], 21.0, 46.0, 1.0, 38.0),
     (Side(HEAD), [22.0, -110.0, -42.0], [40.0, -168.0, -50.0], 17.0, 26.0, 1.0, 38.0)),
];

/// The male's head without the lumps that stand for its fur.
fn thin_head() -> Vec<Row> {
    let rows: Vec<Row> = MALE.rows.iter().map(|row| {
        let (on, a, b, ra, rb, wide, soft) = THIN.iter().find(|(fur, _)| (fur.1, fur.2) == (row.1, row.2)).map_or(*row, |t| t.1);
        (on, drawn(a), drawn(b), ra, rb, wide, soft)
    }).collect();
    MALE.place(&rows)
}

/// Either wolf lean, on the measured bones of a grown one.
pub(crate) fn lean(male: bool) -> Sheet {
    let mut s = sheet(male);
    if male {
        s.head = thin_head();
        s.mass = 38.5;
    }
    let head = [s.spine[4], s.spine[5]];
    s.spine = [[0.0, 0.690, -0.270], [0.0, 0.688, 0.010], [0.0, 0.680, 0.270], [0.0, 0.770, 0.400], head[0], head[1]];
    s.rump = [0.0, 0.668, -0.440];
    s.tail = [[0.0, 0.668, -0.440], [0.0, 0.285, -0.550]];
    s.fore = [
        [0.040, 0.722, 0.205],
        [0.064, 0.555, 0.285],
        [0.071, 0.372, 0.185],
        [0.068, 0.150, 0.215],
        [0.066, 0.044, 0.240],
        [0.066, 0.0, 0.315],
    ];
    s.hind = [
        [0.055, 0.610, -0.360],
        [0.078, 0.385, -0.290],
        [0.070, 0.185, -0.415],
        [0.068, 0.042, -0.385],
        [0.068, 0.0, -0.310],
    ];
    s.flesh = BARE;
    s
}

/// The measures of either; the other wild dogs differ from the female by theirs.
pub(crate) fn sheet(male: bool) -> Sheet {
    let skull = if male { &MALE } else { &SKULL };
    let mut head = skull.head();
    let on = |p: [f32; 3]| skull.at(if male { drawn(p) } else { p });
    if male {
        let rows: Vec<Row> = skull.rows.iter().map(|&(on, a, b, ra, rb, wide, soft)| (on, drawn(a), drawn(b), ra, rb, wide, soft)).collect();
        head = skull.place(&rows);
        head.extend_from_slice(MANE);
    }
    Sheet {
        name: if male { "male grey wolf" } else { "grey wolf" },
        coat: Wild::Wolf { male },
        sight: AnimalEye::Wolf,
        spine: [
            [0.0, 0.715, -0.270],
            [0.0, 0.708, 0.010],
            [0.0, 0.700, 0.300],
            [0.0, 0.780, 0.410],
            [0.0, 0.858, 0.515],
            on([0.0, 8.0, 31.0]),
        ],
        rump: [0.0, 0.680, -0.450],
        ear: [
            skull.at([60.0, -212.0, 112.0]),
            // Keep the male's pinna upright as the tip curls back.
            skull.at(if male { [73.0, -192.0, 189.85] } else { [86.0, -217.0, 189.0] }),
        ],
        ear_cup: if male { [0.43, 2.16] } else { [0.40, 2.35] },
        tail: [[0.0, 0.680, -0.450], [0.0, 0.250, -0.570]],
        fore: [
            [0.040, 0.770, 0.140],
            [0.078, 0.560, 0.290],
            [0.086, 0.420, 0.180],
            [0.077, 0.175, 0.232],
            [0.076, 0.044, 0.258],
            [0.076, 0.0, 0.335],
        ],
        hind: [
            [0.062, 0.630, -0.370],
            [0.088, 0.430, -0.265],
            [0.080, 0.215, -0.470],
            [0.078, 0.042, -0.420],
            [0.078, 0.0, -0.345],
        ],
        sole: false,
        paws: [
            Paw {
                toes: 4,
                wide: 0.098,
                toe: 0.0135,
                claw: 0.022,
            },
            Paw {
                toes: 4,
                wide: 0.086,
                toe: 0.0128,
                claw: 0.020,
            },
        ],
        flesh: FLESH,
        head,
        mask: None,
        cuts: Vec::new(),
        mouth: on([0.0, -10.0, if male { -16.0 } else { -12.0 }]),
        nostril: (on([if male { 10.4 } else { 12.0 }, 4.0, if male { 21.6 } else { 28.5 }]), if male { 0.0055 } else { 0.0054 }),
        lips: (
            [
                on([0.0, -20.0, if male { -9.6 } else { -8.0 }]),
                on([0.0, -90.0, if male { -22.0 } else { -15.0 }]),
            ],
            if male { 0.0014 } else { 0.0019 },
        ),
        eye: skull.at([if male { 35.4 } else { 35.0 }, -138.0, 66.5]),
        eye_radius: if male { 0.0140 } else { 0.0124 },
        gaze: [0.57, 0.05, 0.82],
        mass: if male { 45.0 } else { 40.0 },
        lean: 0.10,
        ribs: 13,
        whiskers: (skull.at([0.0, -38.0, 15.0]), 0.070),
        easy: [0.30, 0.10, -0.24],
        graze: [1.12, 0.60, -0.92],
        bow: 2.4,
        flag: 0.70,
        gaits: vec![
            Gait {
                name: "walk",
                from: 0.0,
                lands: [0.20, 0.70, 0.0, 0.5],
                duty: 0.62,
                lift: 0.08,
                bob: [0.009, 2.0, 0.32],
                rock: [-0.012, 2.0, 0.05],
                arch: [0.0, 0.0],
                sway: 0.022,
                rush: 0.0,
                stride: 1.0,
                tip: 1.0,
            },
            Gait {
                name: "trot",
                from: 0.48,
                lands: [0.5, 1.0, 0.0, 0.5],
                duty: 0.42,
                lift: 0.13,
                bob: [0.022, 2.0, 0.21],
                rock: [0.0, 2.0, 0.0],
                arch: [0.0, 0.0],
                sway: 0.0,
                rush: 0.05,
                stride: 1.0,
                tip: 1.0,
            },
            Gait {
                name: "canter",
                from: 2.6,
                lands: [0.56, 0.36, 0.24, 0.0],
                duty: 0.33,
                lift: 0.16,
                bob: [0.034, 1.0, 0.42],
                rock: [0.075, 1.0, 0.10],
                arch: [0.14, 0.95],
                sway: 0.0,
                rush: 0.3,
                stride: 1.0,
                tip: 1.0,
            },
            // Round the four feet in a circle, twice in the air.
            Gait {
                name: "gallop",
                from: 4.5,
                lands: [0.46, 0.60, 0.12, 0.0],
                duty: 0.20,
                lift: 0.20,
                bob: [0.032, 1.0, 0.34],
                rock: [0.065, 1.0, 0.10],
                arch: [0.30, 0.93],
                sway: 0.0,
                rush: 1.0,
                stride: 1.0,
                tip: 1.0,
            },
        ],
        size: if male { 1.07 } else { 1.0 },
        dog: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_lump_of_fur_is_found_on_his_head() {
        for (fur, _) in THIN {
            assert_eq!(MALE.rows.iter().filter(|r| (r.1, r.2) == (fur.1, fur.2)).count(), 1, "{:?}", fur.1);
        }
    }
}
