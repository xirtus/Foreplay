//! The red fox: forty centimetres at the shoulder, ears as tall as its muzzle is
//! long, and a brush that weighs more than it seems.

use crate::coat::Skin;
use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Plan, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use bevy_math::Vec3;

/// The head, in the millimetres of a wolf's skull, which its own has 0.6 of:
/// solved from six photographs (`tools/marks/fox.json`). The eyes stand a tenth
/// further apart than a wolf's, on a slim muzzle.
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: 0.00116,
    tip: [8.0, 31.0],
    nose: [0.7698, 0.7502],
    lean: 0.0698,
    rows: &[
    // The brain case under the temple muscles, and the crest along it.
    (Mid(HEAD), [0.0, -215.0, 66.0], [0.0, -165.0, 70.0], 38.0, 36.0, 1.22, 30.0),
    (Mid(HEAD), [0.0, -226.0, 101.0], [0.0, -168.0, 91.0], 22.0, 20.0, 2.00, 26.0),
    // The forehead with its fur, which rises steeply from the stop (three
    // photographs from the side agree to 6 mm), and the brows over the eyes.
    (Mid(HEAD), [0.0, -166.0, 105.0], [0.0, -138.0, 95.0], 28.0, 23.0, 1.50, 28.0),
    (Side(HEAD), [22.2, -125.0, 75.0], [47.0, -148.0, 81.5], 8.8, 11.4, 1.00, 20.0),
    // The bridge of the muzzle: flat on top, from the stop to the nose.
    (Mid(HEAD), [0.0, -122.0, 65.0], [0.0, -66.0, 45.0], 17.0, 14.6, 1.40, 16.0),
    (Mid(HEAD), [0.0, -66.0, 45.0], [0.0, -20.0, 28.5], 14.6, 13.0, 1.40, 3.0),
    // The stop, filled with short fur.
    (Mid(HEAD), [0.0, -122.0, 77.0], [0.0, -88.0, 56.0], 17.0, 12.0, 1.50, 24.0),
    // The upper jaw, deep and blunt, that widens under the eyes.
    (Mid(HEAD), [0.0, -110.0, 30.0], [0.0, -27.0, 15.0], 29.0, 20.5, 1.16, 14.0),
    // Lips that hang a little, full where the whiskers grow.
    (Side(HEAD), [12.6, -20.0, 3.5], [22.4, -58.0, 1.5], 12.5, 15.8, 1.00, 12.0),
    (Side(HEAD), [22.4, -58.0, 1.5], [33.1, -118.0, 6.0], 15.8, 19.1, 1.00, 12.0),
    // The loose fold of the upper lip before the corner of the mouth.
    (Side(HEAD), [24.8, -66.0, -7.6], [29.6, -92.0, -4.9], 10.6, 9.2, 1.00, 9.0),
    // Lower jaw round the bone of a scanned skull, which is as deep as in the
    // photographs: the chin, set back under the lip, the body and its angle.
    (Mid(HEAD), [0.0, -27.0, -13.4], [0.0, -52.0, -16.8], 4.3, 10.0, 1.40, 4.0),
    (Mid(HEAD), [0.0, -52.0, -16.8], [0.0, -75.0, -17.5], 10.0, 12.5, 1.40, 0.6),
    (Mid(HEAD), [0.0, -75.0, -17.5], [0.0, -112.0, -18.0], 12.5, 14.0, 1.40, 0.6),
    (Side(HEAD), [16.0, -84.0, -13.2], [38.0, -152.0, -14.0], 10.3, 22.0, 1.00, 14.0),
    // Cheekbones from under the eye to the ear, and the muscle that shuts the
    // jaw, which fills the cheek between them.
    (Side(HEAD), [31.0, -98.0, 28.0], [63.0, -156.0, 33.0], 11.5, 21.0, 1.00, 30.0),
    (Side(HEAD), [52.0, -174.0, 24.0], [43.8, -138.0, 0.0], 28.0, 24.2, 0.95, 24.0),
    // The cheek goes up to the lower lid without a hollow.
    (Side(HEAD), [31.0, -112.0, 41.0], [50.0, -147.0, 45.0], 9.5, 12.0, 1.00, 22.0),
    // The fur that makes the head as broad as it looks: over the temples to
    // the ears, on the cheeks, and the ruff that hangs from them. A wolf's head
    // is 200 mm wide at the eyes and 240 mm at the cheeks, twice its skull
    // (from thirteen photographs, solved for one shape).
    (Side(HEAD), [42.0, -184.0, 78.0], [52.0, -222.0, 78.0], 30.0, 33.0, 1.00, 26.0),
    (Side(HEAD), [68.0, -180.0, 26.0], [90.0, -224.0, 18.0], 33.0, 46.0, 1.00, 26.0),
    (Side(HEAD), [56.0, -172.0, -6.0], [78.0, -222.0, -12.0], 28.0, 44.0, 1.00, 26.0),
    // The crown between the ears is one high cushion of fur.
    (Mid(HEAD), [0.0, -196.0, 114.0], [0.0, -262.0, 118.0], 27.0, 32.0, 2.00, 30.0),
    // Between cheek and ear, so that the ear grows out of the fur.
    (Side(HEAD), [72.0, -226.0, 50.0], [82.0, -252.0, 82.0], 36.0, 26.0, 1.00, 26.0),
    (Mid(HEAD), [0.0, -128.0, -18.0], [0.0, -178.0, -36.0], 16.1, 36.0, 1.00, 26.0),
    // The nose, broader than it is high.
    (Mid(HEAD), [0.0, -16.0, 31.0], [0.0, -3.5, 29.5], 9.0, 8.0, 1.76, 9.0),
    (Mid(HEAD), [0.0, -12.0, 21.0], [0.0, -5.0, 20.5], 8.8, 7.6, 1.40, 6.0),
    ],
};

/// Where the coat paints the line between the lips, so far along the muzzle.
pub(crate) fn lip(z: f32) -> Vec3 {
    SKULL.at([0.0, z, Skin::lip_line(z)]).into()
}

/// Of the length of a wolf's for its height (photograph G in the marks).
const TRUNK: f32 = 0.85;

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
    // The brush, as thick as its waist, hangs to the feet.
    (Mid(TAIL), [0.0, 0.680, -0.455], [0.0, 0.510, -0.545], 0.044, 0.072, 1.00, 0.06),
    (Mid(TAIL), [0.0, 0.510, -0.545], [0.0, 0.290, -0.590], 0.072, 0.076, 1.00, 0.004),
    (Mid(TAIL), [0.0, 0.290, -0.590], [0.0, 0.120, -0.600], 0.076, 0.020, 1.00, 0.004),
    // A thick ruff, as wide as the head.
    (Mid(CHEST), [0.0, 0.640, 0.220], [0.0, 0.690, 0.330], 0.160, 0.150, 0.88, 0.03),
    (Mid(NECK), [0.0, 0.690, 0.330], [0.0, 0.762, 0.430], 0.148, 0.114, 0.98, 0.010),
    (Mid(NAPE), [0.0, 0.762, 0.430], [0.0, 0.826, 0.540], 0.112, 0.074, 0.98, 0.010),
    // The throat comes down from under the jaw.
    (Mid(NAPE), [0.0, 0.7760, 0.5650], [0.0, 0.7433, 0.4469], 0.046, 0.080, 1.1, 0.04),
    // Long straight legs, close together under a narrow chest.
    (Fore(0), [0.052, 0.700, 0.170], [0.074, 0.580, 0.260], 0.080, 0.078, 0.62, 0.11),
    (Fore(0), [0.066, 0.620, 0.150], [0.082, 0.470, 0.195], 0.080, 0.064, 0.66, 0.10),
    (Fore(1), [0.076, 0.560, 0.250], [0.084, 0.430, 0.200], 0.062, 0.049, 0.76, 0.09),
    (Fore(2), [0.084, 0.440, 0.195], [0.080, 0.310, 0.215], 0.046, 0.032, 0.84, 0.03),
    (Fore(2), [0.080, 0.310, 0.215], [0.077, 0.175, 0.232], 0.032, 0.026, 0.90, 0.004),
    (Fore(3), [0.077, 0.175, 0.232], [0.076, 0.050, 0.255], 0.026, 0.024, 1.00, 0.006),
    (Hind(1), [0.046, 0.620, -0.345], [0.066, 0.480, -0.300], 0.111, 0.070, 0.58, 0.10),
    (Hind(1), [0.054, 0.560, -0.400], [0.074, 0.430, -0.365], 0.077, 0.058, 0.62, 0.05),
    // The fold of the flank, from the belly to the knee.
    (Hind(1), [0.040, 0.560, -0.190], [0.064, 0.460, -0.270], 0.044, 0.044, 0.62, 0.10),
    (Hind(2), [0.076, 0.440, -0.300], [0.081, 0.315, -0.395], 0.058, 0.038, 0.70, 0.06),
    (Hind(2), [0.082, 0.315, -0.395], [0.080, 0.215, -0.462], 0.038, 0.026, 0.84, 0.004),
    (Hind(2), [0.083, 0.350, -0.440], [0.080, 0.225, -0.492], 0.016, 0.014, 0.80, 0.04),
    (Hind(3), [0.080, 0.222, -0.482], [0.078, 0.120, -0.452], 0.024, 0.022, 0.90, 0.02),
    (Hind(3), [0.080, 0.215, -0.464], [0.078, 0.050, -0.425], 0.026, 0.023, 1.00, 0.006),
];

/// What is under its fur: the bare body of a wolf with a longer, thinner tail.
const BARE: [Row; crate::wolf::BARE.len()] = {
    let mut rows = [crate::wolf::BARE[0]; crate::wolf::BARE.len()];
    let (mut k, mut tail) = (0, 0);
    while k < rows.len() {
        rows[k] = crate::wolf::BARE[k];
        if matches!(rows[k].0, Mid(TAIL)) {
            rows[k] = TAIL_BONES[tail];
            tail += 1;
        }
        k += 1;
    }
    rows
};

/// It hangs nearly to the ground.
const TAIL_BONES: [Row; 3] = [
    (Mid(TAIL), [0.0, 0.668, -0.445], [0.0, 0.510, -0.530], 0.024, 0.017, 1.00, 0.03),
    (Mid(TAIL), [0.0, 0.510, -0.530], [0.0, 0.310, -0.575], 0.017, 0.012, 1.00, 0.004),
    (Mid(TAIL), [0.0, 0.310, -0.575], [0.0, 0.130, -0.590], 0.012, 0.006, 1.00, 0.004),
];

impl Plan {
    /// A red fox in its winter coat.
    pub fn fox(seed: u64) -> Self {
        let wolf = crate::wolf::sheet(false);
        Self::either_fox(seed, Sheet { mass: 6.0, flesh: FLESH, tail: [[0.0, 0.680, -0.450], [0.0, 0.120, -0.600]], ..wolf })
    }

    /// A red fox as light as real ones, on the bones of a lean wolf made as
    /// long as a fox: what is thick on it is hair. The other is drawn fuller.
    pub fn fox_lean(seed: u64) -> Self {
        let wolf = crate::wolf::lean(false);
        let mut fox = Self::either_fox(seed, Sheet { flesh: &BARE, tail: [[0.0, 0.668, -0.440], [0.0, 0.130, -0.590]], mass: 5.3, ..wolf });
        fox.skin.lean = true;
        fox
    }

    fn either_fox(seed: u64, body: Sheet) -> Self {
        let mut spine = body.spine;
        spine[5] = [0.0, SKULL.nose[0], SKULL.nose[1] + 0.345 * (1.0 - TRUNK)];
        let mut fox = Self::pawed(
            seed,
            Sheet {
                name: "red fox",
                coat: Wild::Fox,
                spine,
                ear: [
                    SKULL.at([66.0, -250.0, 106.0]),
                    SKULL.at([102.0, -230.0, 225.0]),
                ],
                ear_cup: [0.47, 1.90],
                paws: [
                    Paw {
                        toes: 4,
                        wide: 0.080,
                        toe: 0.0125,
                        claw: 0.020,
                    },
                    Paw {
                        toes: 4,
                        wide: 0.072,
                        toe: 0.0118,
                        claw: 0.018,
                    },
                ],
                head: SKULL.head(),
                mouth: SKULL.at([0.0, -10.0, -10.0]),
                nostril: (SKULL.at([11.0, 4.0, 28.5]), 0.0052),
                lips: (
                    [SKULL.at([0.0, -31.0, -14.2]), SKULL.at([0.0, -92.0, -16.5])],
                    0.0008,
                ),
                eye: SKULL.at([40.3, -138.0, 65.0]),
                eye_radius: 0.0189,
                mass: body.mass / (0.49 * 0.49 * 0.49),
                whiskers: (SKULL.at([0.0, -38.0, 15.0]), 0.175),
                size: 0.49,
                ..body
            }
            .shorter(TRUNK),
        );
        // On the watch it stands with a high neck.
        fox.high = [-0.37, -0.07, 0.66];
        fox
    }

    /// The share of hairs with pale tips at a place on the head, 0 to 1.
    pub fn frosted(&self, at: Vec3) -> f32 {
        Skin::fox_frost(SKULL.mm(at / self.skin.size))
    }
}
