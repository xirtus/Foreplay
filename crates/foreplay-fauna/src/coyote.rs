//! The coyote: a wolf of three quarters the length and a third of the weight, slim
//! in the muzzle, with ears a third taller for its head.

use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Plan, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};

/// The head, in the millimetres of a wolf's skull, which its own has 0.77 of:
/// solved from ten photographs (`tools/marks/coyote.json`), eyes, nose and mouth
/// lie as a wolf's do. The muzzle is a tenth narrower, the chin less deep.
#[rustfmt::skip]
pub(crate) const SKULL: Skull = Skull {
    big: 0.00121,
    tip: [8.0, 31.0],
    nose: [0.7698, 0.7859],
    lean: 0.0698,
    rows: &[
    // The brain case under the temple muscles, and the crest along it.
    (Mid(HEAD), [0.0, -215.0, 66.0], [0.0, -165.0, 70.0], 38.0, 36.0, 1.22, 30.0),
    (Mid(HEAD), [0.0, -222.0, 103.0], [0.0, -168.0, 93.0], 21.0, 20.0, 2.00, 26.0),
    // The forehead, broad and a little hollow along the middle, and the brows
    // that stand out over the eyes.
    (Mid(HEAD), [0.0, -166.0, 84.0], [0.0, -136.0, 73.0], 27.0, 22.0, 1.55, 24.0),
    (Side(HEAD), [21.9, -125.0, 75.0], [44.4, -148.0, 81.5], 9.1, 11.5, 1.00, 20.0),
    // The bridge of the muzzle: flat on top, from the stop to the nose.
    (Mid(HEAD), [0.0, -122.0, 54.0], [0.0, -20.0, 28.0], 18.0, 13.0, 1.54, 14.0),
    // The upper jaw, deep and blunt, that widens under the eyes.
    (Mid(HEAD), [0.0, -110.0, 30.0], [0.0, -24.0, 14.0], 29.0, 22.0, 1.28, 14.0),
    // Lips that hang a little, full where the whiskers grow.
    (Side(HEAD), [14.5, -13.0, 9.0], [24.6, -58.0, 5.0], 14.2, 16.5, 1.00, 12.0),
    (Side(HEAD), [24.6, -58.0, 5.0], [35.1, -118.0, 6.0], 16.5, 19.9, 1.00, 12.0),
    // The loose fold of the upper lip before the corner of the mouth.
    (Side(HEAD), [27.3, -66.0, -5.0], [32.6, -92.0, -4.6], 11.5, 9.8, 1.00, 9.0),
    // Lower jaw: the chin, the body and its angle.
    // Laid over two heads in profile, a coyote's own jaw bone (a skull from the side) ends
    // just inside this edge.
    (Mid(HEAD), [0.0, -21.0, -10.5], [0.0, -50.0, -15.0], 9.5, 14.0, 1.48, 5.0),
    (Mid(HEAD), [0.0, -50.0, -15.0], [0.0, -96.0, -20.0], 14.0, 17.0, 1.25, 5.0),
    (Side(HEAD), [17.6, -84.0, -13.2], [38.0, -152.0, -14.0], 10.9, 22.0, 1.00, 22.0),
    // Cheekbones from under the eye to the ear, and the muscle that shuts the
    // jaw, which fills the cheek between them.
    (Side(HEAD), [39.5, -116.0, 27.0], [62.0, -152.0, 36.0], 10.4, 15.0, 1.00, 26.0),
    (Side(HEAD), [52.0, -174.0, 24.0], [44.7, -138.0, 0.0], 28.0, 24.5, 0.95, 24.0),
    // The fur that makes the head as broad as it looks: over the temples to
    // the ears, on the cheeks, and the ruff that hangs from them. A wolf's head
    // is 200 mm wide at the eyes and 240 mm at the cheeks, twice its skull
    // (from thirteen photographs, solved for one shape).
    (Side(HEAD), [45.0, -184.0, 78.0], [57.0, -222.0, 78.0], 31.0, 36.0, 1.00, 26.0),
    (Side(HEAD), [60.0, -180.0, 38.0], [74.0, -224.0, 40.0], 31.0, 42.0, 1.00, 26.0),
    (Side(HEAD), [50.0, -172.0, -6.0], [68.0, -222.0, -10.0], 26.0, 40.0, 1.00, 26.0),
    // Between cheek and ear, so that the ear grows out of the fur.
    (Side(HEAD), [64.0, -224.0, 58.0], [76.0, -250.0, 88.0], 37.0, 26.0, 1.00, 26.0),
    (Mid(HEAD), [0.0, -120.0, -19.1], [0.0, -178.0, -36.0], 16.7, 36.0, 1.10, 26.0),
    // The nose, broader than it is high.
    (Mid(HEAD), [0.0, -16.0, 31.0], [0.0, -3.5, 29.5], 9.0, 8.0, 1.94, 9.0),
    (Mid(HEAD), [0.0, -12.0, 21.0], [0.0, -5.0, 20.5], 8.8, 7.6, 1.54, 6.0),
    ],
};

/// Where the coat paints the line between the lips, so far along the muzzle.
pub(crate) fn lip(z: f32) -> bevy_math::Vec3 {
    SKULL.at([0.0, z, crate::coat::Skin::lip_line(z)]).into()
}

/// Of the length of a wolf's for its height (photograph I in the marks).
const TRUNK: f32 = 0.93;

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

/// The lean wolf's body with the chest and belly 24 mm (of a wolf) deeper: beside
/// photographs of three standing coyotes, whose trunk with its fur is half as
/// deep as they are high, a wolf's is too shallow.
const BARE: [Row; crate::wolf::BARE.len()] = {
    let mut rows = [crate::wolf::BARE[0]; crate::wolf::BARE.len()];
    let (mut k, mut tail) = (0, 0);
    while k < rows.len() {
        rows[k] = crate::wolf::BARE[k];
        // The first five are the ribs and the belly.
        if k < 5 {
            rows[k].1[1] -= DEEPER;
            rows[k].2[1] -= DEEPER;
            rows[k].3 += DEEPER;
            rows[k].4 += DEEPER;
        }
        // The brush reaches below the hocks.
        if matches!(rows[k].0, Mid(TAIL)) {
            rows[k] = TAIL_BONES[tail];
            tail += 1;
        }
        k += 1;
    }
    rows
};
const TAIL_BONES: [Row; 3] = [
    (Mid(TAIL), [0.0, 0.668, -0.445], [0.0, 0.525, -0.520], 0.024, 0.017, 1.00, 0.03),
    (Mid(TAIL), [0.0, 0.525, -0.520], [0.0, 0.355, -0.555], 0.017, 0.012, 1.00, 0.004),
    (Mid(TAIL), [0.0, 0.355, -0.555], [0.0, 0.215, -0.568], 0.012, 0.006, 1.00, 0.004),
];
const DEEPER: f32 = 0.012;

impl Plan {
    /// A coyote in its winter coat, tawny to grey.
    pub fn coyote(seed: u64) -> Self {
        let wolf = crate::wolf::sheet(false);
        Self::either_coyote(seed, Sheet { mass: 14.0, flesh: FLESH, ..wolf })
    }

    /// A coyote as light as real ones, on the bones of a lean wolf made as long
    /// as a coyote: what is thick on it is hair. The other is drawn fuller.
    pub fn coyote_lean(seed: u64) -> Self {
        let wolf = crate::wolf::lean(false);
        let mut coyote = Self::either_coyote(seed, Sheet { mass: 14.0, flesh: &BARE, tail: [[0.0, 0.668, -0.440], [0.0, 0.215, -0.568]], ..wolf });
        coyote.skin.lean = true;
        coyote
    }

    fn either_coyote(seed: u64, body: Sheet) -> Self {
        let mut spine = body.spine;
        spine[5] = [0.0, SKULL.nose[0], SKULL.nose[1] + 0.345 * (1.0 - TRUNK)];
        Self::pawed(
            seed,
            Sheet {
                name: "coyote",
                coat: Wild::Coyote,
                spine,
                ear: [
                    SKULL.at([68.0, -212.0, 104.0]),
                    SKULL.at([102.0, -224.0, 220.0]),
                ],
                ear_cup: [0.345, 2.05],
                paws: [
                    Paw {
                        toes: 4,
                        wide: 0.084,
                        toe: 0.0125,
                        claw: 0.020,
                    },
                    Paw {
                        toes: 4,
                        wide: 0.074,
                        toe: 0.0118,
                        claw: 0.018,
                    },
                ],
                head: SKULL.head(),
                mouth: SKULL.at([0.0, -10.0, -10.0]),
                nostril: (SKULL.at([11.0, 4.0, 28.5]), 0.0052),
                lips: (
                    [SKULL.at([0.0, -20.0, -8.0]), SKULL.at([0.0, -90.0, -15.0])],
                    0.0019,
                ),
                eye: SKULL.at([35.0, -138.0, 66.0]),
                eye_radius: 0.0150,
                mass: body.mass / (0.70 * 0.70 * 0.70),
                whiskers: (SKULL.at([0.0, -38.0, 15.0]), 0.130),
                size: 0.70,
                ..body
            }
            .shorter(TRUNK),
        )
    }
}
