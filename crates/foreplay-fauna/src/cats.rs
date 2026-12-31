//! The cats: one body and one head, drawn from measurements, and each cat a
//! set of them. The parts are always the same and in the same order, so that
//! two cats can be mixed by going part of the way from one to the other.
//!
//! Faces are points marked on photographs of each kind (six to eight of them,
//! from the front and from the side) and solved for one shape in millimetres.

use crate::cat_coat::Cat;
use crate::lion_body::Bare;
use crate::paws::{On, Paw, Row, Sheet, Skull};
use crate::plan::{Bone, Flesh, Gait, Plan, bone, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

/// Places on a face over its fur, in millimetres: out from the middle, ahead
/// of the front teeth and up from the line of the teeth.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Face {
    pub tip: [f32; 3],
    /// Top and bottom of the bare nose, and its outer corner.
    pub nose: [[f32; 3]; 2],
    pub wing: [f32; 3],
    pub iris: [f32; 3],
    pub lip: [f32; 3],
    pub corner: [f32; 3],
    pub chin: [f32; 3],
    /// The top of the head.
    pub crown: [f32; 3],
    /// Where the pads of the whiskers and the cheeks reach furthest out.
    pub pad: [f32; 3],
    pub cheek: [f32; 3],
    /// Middle of the root of the ear, and its tip.
    pub ear: [[f32; 3]; 2],
    /// Width of the ear in ear lengths, and how far round it closes.
    pub cup: [f32; 2],
    /// Radius of the eyeball.
    pub ball: f32,
}

/// The end of a lion's nose on his mask, and what is cut into both: nostrils
/// that run out and up, the groove under the nose, and the line of the mouth.
const LION_NOSE: &[Row] = &[(Side(HEAD), [8.0, 8.0, 48.0], [36.0, -14.0, 52.0], 9.0, 7.0, 1.0, 7.0)];
#[rustfmt::skip]
const LION_CUTS: &[Row] = &[
    (Side(HEAD), [15.0, 16.0, 40.0], [38.0, -8.0, 49.0], 5.5, 2.2, 1.0, 4.0),
    (Mid(HEAD), [0.0, 18.0, 24.0], [0.0, 12.0, -2.0], 2.0, 2.4, 1.0, 6.0),
    (Side(HEAD), [0.0, 13.0, -5.0], [12.0, 11.5, -6.2], 2.0, 2.0, 1.0, 4.0),
    (Side(HEAD), [12.0, 11.5, -6.2], [26.0, 9.0, -8.0], 2.0, 2.0, 1.0, 4.0),
    (Side(HEAD), [26.0, 9.0, -8.0], [46.0, -6.0, -14.5], 2.0, 2.2, 1.0, 4.0),
    (Side(HEAD), [46.0, -6.0, -14.5], [62.0, -40.0, -21.0], 2.2, 2.4, 1.0, 4.0),
    (Side(HEAD), [62.0, -40.0, -21.0], [59.0, -80.0, -28.0], 2.4, 2.0, 1.0, 4.0),
    // Folds beside the bridge, from the eye to the pads.
    (Side(HEAD), [63.0, -102.0, 90.0], [70.0, -77.0, 48.0], 0.7, 0.9, 1.0, 12.0),
    (Side(HEAD), [70.0, -77.0, 48.0], [79.0, -74.0, 14.0], 0.9, 0.7, 1.0, 12.0),
];

/// The body of a cat, in metres as it is drawn: about 70 cm at the shoulder.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Build {
    /// Length of the legs, of the trunk, how deep and how wide it is, against
    /// those of a mountain lion.
    pub leg: f32,
    pub long: f32,
    pub deep: f32,
    pub wide: f32,
    /// Thickness of the neck, of the legs, and breadth of the paws.
    pub neck: f32,
    pub limb: f32,
    pub paw: f32,
    /// How much higher it stands behind.
    pub rump: f32,
    /// How much of that is lost again on the way from the hips to the tail.
    pub fall: f32,
    /// Where the back of the head is carried, up and ahead, and how far the
    /// nose points down.
    pub poll: [f32; 2],
    pub lean: f32,
    /// How much slack skin hangs at the belly.
    pub slack: f32,
    /// Length of the tail and its radius at the root.
    pub tail: [f32; 2],
}

/// Widths and heights are those of eight photographs from the front; how far
/// back things lie is measured on one from the side, with the mouth shut.
pub(crate) const PUMA: Face = Face {
    tip: [0.0, 9.1, 33.5],
    nose: [[0.0, 5.9, 42.5], [0.0, 7.5, 17.7]],
    wing: [20.3, -5.4, 28.2],
    iris: [34.4, -79.0, 74.7],
    lip: [0.0, 1.2, 9.0],
    corner: [25.1, -42.6, 3.0],
    chin: [0.0, -4.3, -17.0],
    crown: [0.0, -133.7, 133.0],
    pad: [38.2, -19.8, 14.7],
    cheek: [68.4, -117.3, 47.3],
    ear: [[64.0, -196.6, 86.0], [83.5, -215.5, 184.0]],
    cup: [0.30, 0.40],
    ball: 13.9,
};

/// The others from six to eight photographs each, in the same way.
pub(crate) const LIONESS: Face = Face {
    tip: [0.0, 13.1, 59.8],
    nose: [[0.0, 8.0, 73.0], [0.0, 10.9, 34.2]],
    wing: [34.3, -11.0, 50.7],
    iris: [51.8, -111.7, 111.2],
    lip: [0.0, 4.4, 6.3],
    corner: [43.5, -67.8, -17.6],
    chin: [0.0, -2.4, -52.9],
    crown: [0.0, -187.0, 185.8],
    pad: [59.0, -37.1, 15.0],
    cheek: [103.1, -160.9, 49.8],
    ear: [[105.9, -237.0, 89.9], [143.0, -266.3, 206.3]],
    cup: [0.39, 0.40],
    ball: 18.2,
};

pub(crate) const LION: Face = Face {
    tip: [0.0, 12.0, 60.0],
    nose: [[0.0, 5.0, 76.0], [0.0, 14.0, 30.0]],
    wing: [39.0, -19.0, 51.0],
    iris: [60.0, -131.0, 135.0],
    lip: [0.0, 8.0, -3.0],
    corner: [59.0, -78.0, -26.0],
    chin: [0.0, 2.0, -60.0],
    crown: [0.0, -215.0, 228.0],
    pad: [80.0, -31.0, 6.0],
    cheek: [111.0, -177.0, 70.0],
    ear: [[159.0, -288.8, 135.2], [206.0, -342.3, 231.7]],
    cup: [0.36, 0.40],
    ball: 19.5,
};

pub(crate) const TIGER: Face = Face {
    tip: [0.0, 12.7, 48.6],
    nose: [[0.0, 6.9, 63.7], [0.0, 12.3, 22.6]],
    wing: [36.4, -13.1, 42.1],
    iris: [55.7, -124.6, 122.8],
    lip: [0.0, 6.1, -2.2],
    corner: [50.8, -73.2, -17.1],
    chin: [0.0, 1.3, -42.7],
    crown: [0.0, -202.3, 208.5],
    pad: [65.7, -29.7, 19.3],
    cheek: [126.3, -168.9, 65.8],
    ear: [[117.1, -279.9, 135.0], [155.0, -321.3, 264.3]],
    cup: [0.36, 0.40],
    ball: 18.5,
};

pub(crate) const LEOPARD: Face = Face {
    tip: [0.0, 4.8, 41.8],
    nose: [[0.0, 1.2, 51.7], [0.0, 4.5, 22.2]],
    wing: [25.0, -12.2, 35.5],
    iris: [39.4, -88.9, 82.1],
    lip: [0.0, 0.2, -0.3],
    corner: [37.6, -52.2, -10.8],
    chin: [0.0, 1.8, -33.5],
    crown: [0.0, -144.8, 141.5],
    pad: [44.3, -16.1, 13.3],
    cheek: [80.6, -120.5, 44.2],
    ear: [[75.1, -216.0, 75.9], [88.0, -216.0, 167.3]],
    cup: [0.37, 0.40],
    ball: 15.4,
};

pub(crate) const BOBCAT: Face = Face {
    tip: [0.0, 2.2, 27.2],
    nose: [[0.0, 1.3, 33.2], [0.0, 1.8, 15.4]],
    wing: [13.1, -2.0, 22.4],
    iris: [24.4, -35.1, 51.1],
    lip: [0.0, 0.9, 2.7],
    corner: [18.4, -19.7, -4.6],
    chin: [0.0, -0.6, -17.9],
    crown: [0.0, -57.6, 86.5],
    pad: [29.0, -14.6, 7.5],
    cheek: [61.1, -46.9, 26.3],
    ear: [[43.0, -83.7, 75.4], [58.0, -94.1, 135.1]],
    cup: [0.42, 0.40],
    ball: 11.5,
};

pub(crate) const HOUSE: Face = Face {
    tip: [0.0, -1.0, 21.5],
    nose: [[0.0, -1.5, 25.0], [0.0, -2.8, 12.5]],
    wing: [7.5, -4.6, 18.0],
    iris: [20.0, -23.5, 35.0],
    lip: [0.0, -3.6, 4.9],
    corner: [11.5, -12.0, 1.0],
    chin: [0.0, -5.0, -8.0],
    crown: [0.0, -42.0, 62.0],
    pad: [17.5, -9.0, 9.0],
    cheek: [43.0, -40.0, 21.0],
    ear: [[29.0, -52.0, 50.0], [44.0, -56.0, 101.0]],
    cup: [0.37, 0.55],
    ball: 9.6,
};

pub(crate) const LYNX: Face = Face {
    tip: [0.0, 4.0, 29.0],
    nose: [[0.0, 0.5, 33.0], [0.0, 1.5, 15.0]],
    wing: [11.5, -3.5, 21.5],
    iris: [26.5, -35.0, 48.0],
    lip: [0.0, -1.0, 2.0],
    corner: [22.0, -19.0, -4.0],
    chin: [0.0, -1.0, -17.0],
    crown: [0.0, -72.0, 98.6],
    pad: [29.0, -13.0, 10.0],
    cheek: [64.0, -48.0, 28.0],
    ear: [[42.0, -80.0, 78.0], [57.0, -89.0, 137.0]],
    cup: [0.39, 0.40],
    ball: 11.5,
};

const PUMA_BUILD: Build = Build {
    leg: 1.0,
    long: 0.90,
    deep: 1.0,
    wide: 1.0,
    neck: 1.12,
    limb: 1.0,
    paw: 1.0,
    rump: 0.0,
    fall: 0.0,
    poll: [0.814, 0.592],
    lean: 0.14,
    slack: 1.0,
    tail: [0.84, 0.033],
};

/// A shorthaired cat, its head large for its body.
pub(crate) const HOUSE_BUILD: Build = Build {
    leg: 1.0,
    long: 0.98,
    deep: 1.02,
    wide: 0.95,
    neck: 1.04,
    limb: 0.97,
    paw: 0.92,
    rump: 0.055,
    fall: 0.7,
    poll: [0.850, 0.560],
    lean: 0.14,
    slack: 0.7,
    tail: [0.74, 0.030],
};

const LION_BUILD: Build = Build {
    deep: 1.10,
    wide: 1.04,
    neck: 1.30,
    limb: 1.12,
    paw: 1.18,
    rump: -0.03,
    fall: 0.0,
    poll: [0.818, 0.612],
    lean: 0.14,
    slack: 0.9,
    tail: [0.72, 0.020],
    long: 0.93,
    ..PUMA_BUILD
};

const LIONESS_BUILD: Build = Build {
    deep: 1.05,
    wide: 0.98,
    neck: 1.24,
    limb: 1.05,
    paw: 1.10,
    poll: [0.785, 0.660],
    leg: 1.06,
    long: 0.91,
    tail: [0.72, 0.019],
    ..LION_BUILD
};

const TIGER_BUILD: Build = Build {
    leg: 0.97,
    long: 1.00,
    deep: 1.09,
    wide: 1.06,
    neck: 1.32,
    limb: 1.18,
    paw: 1.25,
    poll: [0.780, 0.700],
    lean: 0.14,
    slack: 1.1,
    tail: [0.74, 0.027],
    ..PUMA_BUILD
};

const LEOPARD_BUILD: Build = Build {
    leg: 1.02,
    long: 0.96,
    deep: 1.03,
    neck: 1.20,
    limb: 1.02,
    paw: 1.10,
    poll: [0.745, 0.700],
    lean: 0.14,
    slack: 0.8,
    tail: [0.88, 0.024],
    ..PUMA_BUILD
};

const BOBCAT_BUILD: Build = Build {
    leg: 1.09,
    long: 0.84,
    deep: 0.97,
    wide: 1.0,
    neck: 1.16,
    limb: 1.0,
    paw: 1.05,
    rump: 0.05,
    fall: 0.7,
    poll: [0.850, 0.560],
    lean: 0.14,
    slack: 0.7,
    tail: [0.24, 0.034],
};

/// Flesh of the trunk and the legs.
#[rustfmt::skip]
const FLESH: &[Row] = &[
    (Mid(CHEST), [0.0, 0.532, 0.330], [0.0, 0.512, 0.034], 0.136, 0.153, 0.76, 0.08),
    (Mid(CHEST), [0.0, 0.624, 0.260], [0.0, 0.625, 0.000], 0.058, 0.051, 0.95, 0.09),
    (Mid(CHEST), [0.0, 0.546, 0.380], [0.0, 0.479, 0.225], 0.086, 0.063, 0.95, 0.10),
    (Mid(LOIN), [0.0, 0.525, 0.034], [0.0, 0.565, -0.282], 0.162, 0.128, 0.82, 0.02),
    (Mid(LOIN), [0.0, 0.631, 0.000], [0.0, 0.617, -0.282], 0.035, 0.066, 1.15, 0.05),
    (Mid(PELVIS), [0.0, 0.574, -0.282], [0.0, 0.557, -0.446], 0.116, 0.089, 0.98, 0.02),
    (Mid(PELVIS), [0.0, 0.606, -0.282], [0.0, 0.596, -0.469], 0.093, 0.074, 1.15, 0.05),
    // Loose skin between the chest and the arm.
    (Side(CHEST), [0.050, 0.480, 0.290], [0.070, 0.425, 0.225], 0.058, 0.058, 0.90, 0.10),
    // The muscles of the shoulder and the thigh, over the blade and the hip.
    (Fore(0), [0.052, 0.635, 0.180], [0.084, 0.500, 0.345], 0.056, 0.074, 0.68, 0.040),
    (Fore(0), [0.074, 0.545, 0.165], [0.090, 0.455, 0.235], 0.064, 0.054, 0.74, 0.035),
    (Fore(1), [0.082, 0.480, 0.330], [0.091, 0.385, 0.282], 0.064, 0.061, 0.86, 0.020),
    (Fore(2), [0.091, 0.370, 0.284], [0.087, 0.190, 0.326], 0.057, 0.042, 0.88, 0.008),
    (Fore(2), [0.087, 0.190, 0.326], [0.086, 0.130, 0.339], 0.042, 0.038, 0.90, 0.002),
    (Fore(3), [0.086, 0.135, 0.338], [0.084, 0.052, 0.362], 0.035, 0.032, 1.05, 0.002),
    // The bone at the back of the wrist, and the small toe inside it that
    // never touches the ground.
    (Fore(3), [0.087, 0.146, 0.309], [0.087, 0.126, 0.308], 0.014, 0.012, 1.00, 0.012),
    (Fore(3), [0.061, 0.098, 0.350], [0.056, 0.078, 0.358], 0.009, 0.010, 1.00, 0.005),
    // The thigh runs flat into the flank in front and the rump behind.
    (Hind(1), [0.056, 0.560, -0.365], [0.078, 0.385, -0.366], 0.116, 0.064, 0.70, 0.050),
    (Hind(1), [0.066, 0.545, -0.455], [0.082, 0.375, -0.440], 0.082, 0.050, 0.78, 0.040),
    // The fold of skin from the flank to the knee.
    (Hind(1), [0.056, 0.530, -0.240], [0.070, 0.400, -0.350], 0.050, 0.036, 0.62, 0.060),
    // The calf.
    (Hind(2), [0.080, 0.365, -0.372], [0.087, 0.240, -0.468], 0.057, 0.040, 0.78, 0.010),
    (Hind(2), [0.083, 0.350, -0.436], [0.088, 0.225, -0.494], 0.042, 0.030, 0.84, 0.014),
    (Hind(2), [0.087, 0.240, -0.468], [0.088, 0.200, -0.496], 0.039, 0.033, 0.82, 0.006),
    // The heel and the long foot.
    (Hind(3), [0.088, 0.216, -0.528], [0.086, 0.130, -0.506], 0.022, 0.022, 0.90, 0.030),
    (Hind(3), [0.088, 0.200, -0.500], [0.086, 0.052, -0.474], 0.034, 0.033, 0.96, 0.008),
];

/// Lowest place of the trunk that legs may grow longer under.
const ELBOW: f32 = 0.385;

impl Build {
    /// Where a place on the mountain lion is on this cat.
    fn at(&self, [x, y, z]: [f32; 3]) -> [f32; 3] {
        let y = if y < ELBOW {
            y * self.leg
        } else {
            ELBOW * self.leg + (y - ELBOW) * self.deep
        };
        let behind = (0.5 - z * 1.6).clamp(0.0, 1.0) * (1.0 - self.fall * crate::coat::smooth(-0.32, -0.50, z));
        [x * self.wide, y * (1.0 + self.rump * behind), z * self.long]
    }

    fn rows(&self) -> Vec<Row> {
        let one = |&(on, a, b, ra, rb, wide, soft): &Row| {
            let (thick, wide) = match on {
                Mid(_) | Side(_) => (self.deep, wide * self.wide / self.deep),
                Fore(0) | Hind(1) => (0.5 * (self.deep + self.limb), wide),
                Fore(_) | Hind(_) => (self.limb, wide),
            };
            (
                on,
                self.at(a),
                self.at(b),
                ra * thick,
                rb * thick,
                wide,
                soft,
            )
        };
        FLESH.iter().map(one).collect()
    }

    /// The middle of the tail from its root to its tip: down behind the legs,
    /// then up again at the end. A stump is one piece.
    fn tail(&self, root: Vec3) -> Vec<Vec3> {
        // Which way each sixth of it goes, in radians below the level.
        let ways: &[f32] = if self.tail[0] < 0.4 {
            &[0.55]
        } else {
            &[0.55, 1.05, 1.22, 1.05, 0.55, 0.05]
        };
        let mut all = vec![root];
        for way in ways {
            all.push(
                all[all.len() - 1]
                    + vec3(0.0, -way.sin(), -way.cos()) * self.tail[0] / ways.len() as f32,
            );
        }
        all
    }
}

/// What a face solved from photographs puts on the animal that wears it.
pub(crate) struct Worn {
    pub mask: Flesh,
    pub nose: Vec<Row>,
    pub cuts: Vec<Row>,
    pub ear: [[f32; 3]; 2],
    pub nostril: ([f32; 3], f32),
    pub lips: ([[f32; 3]; 2], f32),
    pub eye: [f32; 3],
    pub whiskers: ([f32; 3], f32),
}

impl Worn {
    /// `big` is its size over that of its marks.
    pub(crate) fn new(who: Cat, f: &Face, skull: &Skull, big: f32) -> Self {
        // Its face, one skin.
        let which = crate::mask::of(who);
        let mm = skull.big;
        let set = |&(on, p, q, ra, rb, wide, soft): &Row| {
            (
                on,
                skull.at(p),
                skull.at(q),
                ra * mm,
                rb * mm,
                wide,
                soft * mm,
            )
        };
        // Its nose, nostrils and lips are the lion's, drawn over its own marks.
        let part = |&(on, p, q, ra, rb, wide, soft): &Row| {
            let k = f.iris[0] / LION.iris[0];
            let [p, q] = [p, q].map(|p| crate::mask::carried(which, p));
            set(&(on, p, q, ra * k, rb * k, wide, soft * k))
        };
        // The line of the mouth hangs lower at the sides than a lion's.
        let hang = |row: &Row| {
            let mut row = *row;
            // Nor do the slits of the nostrils run out as far.
            if row.2[0] == 38.0 && matches!(who, Cat::Tiger | Cat::Puma | Cat::Bobcat | Cat::Lynx | Cat::House | Cat::Leopard) {
                row.2 = [31.0, -2.0, 46.5];
                row.4 = 1.6;
            }
            // The lips of the others close tightly.
            let shut = match who {
                Cat::Bobcat | Cat::Lynx | Cat::House => 0.25,
                Cat::Puma | Cat::Tiger => 0.60,
                Cat::Leopard => 0.38,
                Cat::Lion | Cat::Lioness => 1.0,
            };
            if row.2[2] < 0.0 {
                // Fur closes over the corner of a bobcat's.
                let shut = if matches!(who, Cat::Bobcat | Cat::Lynx | Cat::House) && row.2[0] > 50.0 { 0.22 } else { shut };
                // On a mountain lion the pads lie on the chin, but for the middle.
                let shut = if who == Cat::Puma && row.2[0] > 20.0 { 0.35 * shut } else { shut };
                row.3 *= shut;
                row.4 *= shut;
            }
            if row.1[0] == 0.0 && row.2[0] == 0.0 {
                row.2[2] -= crate::lion_coat::droop(who, 0.0);
            }
            if row.1[2] < 0.0 && row.2[2] < 0.0 {
                for p in [&mut row.1, &mut row.2] {
                    p[2] -= crate::lion_coat::droop(who, p[0]);
                }
            }
            row
        };
        // A lynx has no folds beside its bridge.
        // Its fur closes over the sides of its mouth: only the middle is open.
        let folds = |row: &&Row| who != Cat::Lynx || row.6 < 12.0 && !(row.2[2] < 0.0 && row.1[0] > 20.0);
        let cuts = LION_CUTS.iter().filter(folds).map(|row| part(&hang(row))).collect();
        // The fur of the tip was measured with the ear.
        let tall = 0.92;
        Self {
            mask: crate::mask::flesh(which, |p| skull.at(p).into(), mm),
            nose: LION_NOSE.iter().map(part).collect(),
            cuts,
            // Its root lies in the fur of the head, not on it.
            ear: [-0.24, tall].map(|t| skull.at([0, 1, 2].map(|i| f.ear[0][i] + t * (f.ear[1][i] - f.ear[0][i])))),
            nostril: (
                skull.at([
                    0.56 * f.wing[0],
                    f.wing[1] + 4.0,
                    0.45 * f.wing[2] + 0.55 * f.nose[1][2],
                ]),
                0.14 * f.wing[0] * mm,
            ),
            lips: (
                [
                    skull.at([0.0, f.lip[1] - 14.0, f.lip[2] - 4.0]),
                    skull.at([0.0, f.corner[1], f.corner[2] + 1.0]),
                ],
                0.0014 * big * f.iris[0] / 37.0,
            ),
            eye: skull.at(crate::mask::ball(which)),
            whiskers: (skull.at([0.0, f.pad[1] + 8.0, f.pad[2]]), if who == Cat::House { 4.2 } else { 3.0 } * f.pad[0] * mm),
        }
    }
}

/// What else tells one cat from another.
pub(crate) struct Kind {
    pub name: &'static str,
    pub who: Cat,
    pub sight: AnimalEye,
    pub face: Face,
    pub build: Build,
    /// Its body in real millimetres, where that is known.
    pub bare: Option<Bare>,
    /// Metres at the shoulder over what it is drawn at.
    pub size: f32,
    /// How much larger its head is than its marks, which lack a scale: its
    /// length beside the height of the shoulder, from photographs of the side.
    pub big: f32,
    /// Kilograms at that size.
    pub mass: f32,
    /// How clearly its muscles show.
    pub lean: f32,
}

impl Plan {
    /// A mountain lion, the cat that hunts deer.
    pub fn puma(seed: u64) -> Self {
        Self::cat(
            seed,
            &Kind {
                name: "mountain lion",
                who: Cat::Puma,
                sight: AnimalEye::Puma,
                face: PUMA,
                build: PUMA_BUILD,
                bare: Some(crate::lion_body::PUMA),
                size: 1.0,
                big: 1.05,
                mass: 62.0,
                lean: 0.34,
            },
        )
    }

    /// A grown lion with his mane.
    pub fn lion(seed: u64) -> Self {
        let build = LION_BUILD;
        Self::cat(
            seed,
            &Kind {
                name: "lion",
                who: Cat::Lion,
                sight: AnimalEye::Lion,
                face: LION,
                build,
                bare: Some(crate::lion_body::LION),
                size: 1.60,
                big: 1.13,
                mass: 205.0,
                lean: 0.34,
            },
        )
    }

    /// A lioness, who does most of the hunting.
    pub fn lioness(seed: u64) -> Self {
        let build = LIONESS_BUILD;
        Self::cat(
            seed,
            &Kind {
                name: "lioness",
                who: Cat::Lioness,
                sight: AnimalEye::Lioness,
                face: LIONESS,
                build,
                bare: Some(crate::lion_body::LIONESS),
                size: 1.22,
                big: 1.13,
                mass: 130.0,
                lean: 0.38,
            },
        )
    }

    /// A tiger.
    pub fn tiger(seed: u64) -> Self {
        Self::tiger_with(seed, AnimalEye::Tiger)
    }

    /// A white tiger: a Bengal tiger that makes no yellow and red pigment, so
    /// that its coat is cream, its stripes are dark brown, its eyes blue and
    /// its nose is pink. Its body is that of any other tiger.
    pub fn white_tiger(seed: u64) -> Self {
        let mut plan = Self::tiger_with(seed, AnimalEye::WhiteTiger);
        plan.skin.pale = true;
        plan
    }

    fn tiger_with(seed: u64, sight: AnimalEye) -> Self {
        let build = TIGER_BUILD;
        Self::cat(
            seed,
            &Kind {
                name: "tiger",
                who: Cat::Tiger,
                sight,
                face: TIGER,
                build,
                bare: Some(crate::lion_body::TIGER),
                size: 1.36,
                big: 1.13,
                mass: 190.0,
                lean: 0.3,
            },
        )
    }

    /// A leopard; the shark of that name has its own module.
    pub fn leopard(seed: u64) -> Self {
        let build = LEOPARD_BUILD;
        Self::cat(
            seed,
            &Kind {
                name: "leopard",
                who: Cat::Leopard,
                sight: AnimalEye::Leopard,
                face: LEOPARD,
                build,
                bare: Some(crate::lion_body::LEOPARD),
                size: 0.95,
                big: 1.04,
                mass: 58.0,
                lean: 0.34,
            },
        )
    }

    /// A bobcat, smaller and shorter in the ear than the lynx.
    pub fn bobcat(seed: u64) -> Self {
        let build = BOBCAT_BUILD;
        Self::cat(
            seed,
            &Kind {
                name: "bobcat",
                who: Cat::Bobcat,
                sight: AnimalEye::Bobcat,
                face: BOBCAT,
                build,
                bare: Some(crate::lion_body::BOBCAT),
                size: 0.60,
                big: 1.0,
                mass: 10.0,
                lean: 0.26,
            },
        )
    }

    pub(crate) fn cat(seed: u64, c: &Kind) -> Self {
        let (f, b) = (&c.face, &c.build);
        // The face in millimetres, carried by an animal drawn at one size.
        let mm = 0.001 * c.big / c.size;
        // What a real millimetre is drawn at.
        let real = 0.001 / c.size;
        let back = Self::poll(f);
        let mut skull = Skull {
            rows: &[],
            big: mm,
            tip: [back[1], back[2]],
            nose: c.bare.map_or(b.poll, |w| w.nape(real)),
            lean: b.lean,
        };
        let [_, up, ahead] = skull.at(f.tip);
        (skull.tip, skull.nose) = ([f.tip[1], f.tip[2]], [up, ahead]);
        let poll = skull.at(back);
        let chest = b.at([0.0, 0.590, 0.339]);
        let nape = |t: f32, up: f32| {
            [
                0.0,
                chest[1] + (poll[1] - chest[1]) * t + up,
                chest[2] + (poll[2] - chest[2]) * t,
            ]
        };
        let ([hips, loin, chest, mid], rump, fore, hind) = if let Some(w) = &c.bare {
            let at = |p| w.at(p, real);
            (w.spine.map(at), at(w.rump), w.fore.map(at), w.hind.map(at))
        } else {
            (
                [b.at([0.0, 0.655, -0.282]), b.at([0.0, 0.624, 0.011]), chest, nape(0.52, 0.004)],
                b.at([0.0, 0.615, -0.480]),
                [
                b.at([0.044, 0.672, 0.169]),
                b.at([0.084, 0.512, 0.385]),
                b.at([0.095, 0.370, 0.248]),
                b.at([0.086, 0.140, 0.339]),
                b.at([0.084, 0.046, 0.368]),
                b.at([0.084, 0.0, 0.470]),
            ],
                [
                b.at([0.064, 0.590, -0.412]),
                b.at([0.100, 0.368, -0.335]),
                b.at([0.088, 0.208, -0.520]),
                b.at([0.086, 0.044, -0.476]),
                b.at([0.086, 0.000, -0.368]),
            ],
            )
        };
        let mut flesh = c.bare.map_or_else(|| b.rows(), |w| w.rows(real));
        if c.bare.is_none() {
            for (on, p, q, ra, rb, wide, soft) in [
                (
                    Mid(CHEST),
                    b.at([0.0, 0.555, 0.282]),
                    nape(0.30, -0.024),
                    0.122,
                    0.106,
                    0.78,
                    0.08,
                ),
                (
                    Mid(NECK),
                    nape(0.28, -0.024),
                    nape(0.62, -0.026),
                    0.104,
                    0.090,
                    0.78,
                    0.06,
                ),
                (
                    Mid(NAPE),
                    nape(0.62, -0.026),
                    nape(0.98, -0.034),
                    0.090,
                    0.066,
                    0.90,
                    0.05,
                ),
                // The throat, down from the jaw to the breast.
                (
                    Mid(NECK),
                    nape(0.40, -0.066),
                    nape(0.88, -0.078),
                    0.078,
                    0.056,
                    0.84,
                    0.07,
                ),
            ] {
                // A head that is one skin already ends in a neck of its own: the
                // trunk's must not swell the face.
                let (q, rb, soft) = if matches!(on, Mid(NAPE | NECK)) {
                    let q = [0, 1, 2].map(|i| p[i] + (q[i] - p[i]) * 0.58);
                    (q, ra + (rb - ra) * 0.58, 0.022)
                } else {
                    (q, rb, soft)
                };
                flesh.push((on, p, q, ra * b.neck, rb * b.neck, wide, soft));
            }
            // Under his mane a lion's neck is as deep as his chest.
            if c.who == Cat::Lion {
                for (on, p, q, r) in [
                    (
                        Mid(CHEST),
                        b.at([0.0, 0.500, 0.330]),
                        nape(0.35, -0.070),
                        0.120,
                    ),
                    (Mid(NECK), nape(0.30, -0.050), nape(0.55, -0.040), 0.122),
                ] {
                    flesh.push((on, p, q, r, r, 0.86, 0.03));
                }
            }
            // Loose skin under the belly.
            let sag = 0.046 * b.slack * b.deep;
            flesh.push((
                Mid(LOIN),
                b.at([0.0, 0.419, -0.023]),
                b.at([0.0, 0.461, -0.215]),
                sag * 0.25,
                sag,
                1.0,
                0.09,
            ));
        }
        let head = Worn::new(c.who, f, &skull, c.big / c.size);
        flesh.extend(&head.nose);
        let tail = b.tail(Vec3::from_array(c.bare.map_or(b.at([0.0, 0.622, -0.497]), |_| [rump[0], rump[1], rump[2] - 0.01])));
        let gaze = [0.40, 0.05, 0.91];
        // On the body of a lynx it goes down to the ground like a lynx.
        let like_lynx = matches!(c.who, Cat::Bobcat | Cat::House);
        let mut plan = Self::pawed(
            seed,
            Sheet {
                name: c.name,
                coat: Wild::Cat(c.who),
                sight: c.sight,
                spine: [hips, loin, chest, mid, poll, skull.at(f.tip)],
                rump,
                ear: head.ear,
                ear_cup: f.cup,
                tail: [tail[0].into(), tail[1].into()],
                fore,
                hind,
                sole: false,
                paws: [
                    Paw {
                        toes: 4,
                        wide: c.bare.map_or(0.104 * b.paw, |w| w.paws[0] * w.grown * real),
                        toe: 0.0200 * b.paw,
                        claw: 0.0,
                    },
                    Paw {
                        toes: 4,
                        wide: c.bare.map_or(0.092 * b.paw, |w| w.paws[1] * w.grown * real),
                        toe: 0.0186 * b.paw,
                        claw: 0.0,
                    },
                ],
                flesh: &[],
                head: flesh,
                mask: Some(head.mask),
                cuts: head.cuts,
                mouth: skull.at([0.0, f.lip[1] - 14.0, f.lip[2] - 6.0]),
                nostril: head.nostril,
                lips: head.lips,
                eye: head.eye,
                eye_radius: f.ball * mm,
                gaze,
                mass: c.mass / c.size.powi(3),
                lean: c.lean,
                ribs: 13,
                whiskers: head.whiskers,
                easy: [0.16, 0.06, -0.12],
                // A house cat's forelegs are longer beside its neck: it crouches deeper.
                graze: if c.who == Cat::House { [1.38, 0.82, -1.05] } else if like_lynx { [1.30, 0.70, -1.00] } else { [1.10, 0.60, -0.70] },
                bow: if c.who == Cat::House { 5.0 } else if like_lynx { 4.2 } else { 3.2 },
                flag: 0.35,
                gaits: gaits(),
                size: c.size,
                dog: None,
            },
        );
        plan.long_tail(&tail, b.tail[1]);
        plan
    }

    /// Where the neck takes hold of the head.
    pub(crate) fn poll(f: &Face) -> [f32; 3] {
        [0.0, f.crown[1] - 0.38 * f.iris[0], 0.55 * f.crown[2]]
    }

    /// The bones and flesh of a tail that bends in more than one place. The
    /// first bone is [`bone::TAIL`]; the others come after the legs.
    fn long_tail(&mut self, line: &[Vec3], root: f32) {
        let k = self.skin.size;
        let mut on = TAIL;
        let n = line.len() - 1;
        for (i, w) in line.windows(2).enumerate() {
            let [a, b] = [w[0] * k, w[1] * k];
            if i > 0 {
                self.bones.push(Bone {
                    parent: Some(on),
                    head: a,
                    tail: b,
                });
                on = self.bones.len() - 1;
            }
            // Eight pieces to a bone, on a smooth bow through its joints.
            // Broad where it leaves the rump.
            let r = |t: f32| root * k * (1.0 - 0.36 * t / n as f32) * (1.0 + 0.6 * (-2.6 * t).exp());
            let [p, q] = [line[i.saturating_sub(1)] * k, line[(i + 2).min(n)] * k];
            let bow = |t: f32| {
                let c = 2.0 * p - 5.0 * a + 4.0 * b - q;
                a + 0.5 * t * ((b - p) + t * (c + t * (3.0 * (a - b) + q - p)))
            };
            for j in 0..8 {
                let [s, e] = [j, j + 1].map(|j| j as f32 / 8.0);
                let (ra, rb) = (r(i as f32 + s), r(i as f32 + e));
                self.flesh.push(Flesh {
                    bone: on,
                    a: bow(s),
                    b: bow(e),
                    ra,
                    rb,
                    wide: 1.0,
                    // Below 0 it goes on from the one before.
                    soft: if i + j == 0 { 0.03 } else { -0.002 } * k,
                    flush: false,
                });
            }
        }
    }

    /// The bones of a long tail after the first.
    pub(crate) fn tail_bones(&self) -> std::ops::Range<usize> {
        self.legs[3].foot + 1..self.first_toe().or(self.first_of_face()).unwrap_or(self.bones.len())
    }
}

/// How a big cat goes: a long loose walk, a short trot, and leaps in which the
/// back does half of the work.
fn gaits() -> Vec<Gait> {
    let walk = Gait {
        name: "walk",
        from: 0.0,
        lands: [0.20, 0.70, 0.0, 0.5],
        duty: 0.66,
        lift: 0.08,
        bob: [0.007, 2.0, 0.32],
        rock: [-0.010, 2.0, 0.05],
        arch: [0.0, 0.0],
        sway: 0.034,
        rush: 0.0,
        stride: 1.06,
        tip: 0.9,
    };
    vec![
        walk,
        Gait {
            name: "trot",
            from: 0.55,
            lands: [0.5, 1.0, 0.0, 0.5],
            duty: 0.45,
            lift: 0.12,
            bob: [0.018, 2.0, 0.21],
            rock: [0.0, 2.0, 0.0],
            sway: 0.0,
            rush: 0.05,
            stride: 1.0,
            ..walk
        },
        Gait {
            name: "bound",
            from: 1.9,
            lands: [0.46, 0.56, 0.08, 0.0],
            duty: 0.23,
            lift: 0.20,
            bob: [0.045, 1.0, 0.34],
            rock: [0.080, 1.0, 0.10],
            arch: [0.32, 0.93],
            sway: 0.0,
            rush: 0.8,
            stride: 1.0,
            ..walk
        },
    ]
}

/// Whether a bone is one of a tail, for the coat.
pub(crate) fn in_tail(on: usize) -> bool {
    on == bone::TAIL || on > bone::LEGS + 17
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_cat_sane(plan: &Plan) {
        assert!(!plan.bones.is_empty() && !plan.flesh.is_empty());
        for (i, b) in plan.bones.iter().enumerate() {
            assert!(b.head.is_finite() && b.tail.is_finite(), "{} bone {i} non-finite", plan.name);
            if let Some(p) = b.parent {
                assert!(p < i, "{} bone {i} parent {p} not topological", plan.name);
            }
        }
        for (i, f) in plan.flesh.iter().enumerate() {
            assert!(f.bone < plan.bones.len(), "{} flesh {i} bone oob", plan.name);
            assert!(f.a.is_finite() && f.b.is_finite() && f.ra.is_finite() && f.rb.is_finite());
            // `flesh[0]` carries the measured SDF face-mask sentinel on `bone::HEAD`.
            if i == 0 {
                assert_eq!(f.bone, bone::HEAD, "{} mask sentinel must attach to HEAD", plan.name);
            } else {
                assert!(
                    f.ra > 0.0 && f.rb > 0.0 && f.wide > 0.0,
                    "{} flesh {i} non-positive: ra={} rb={} wide={}",
                    plan.name,
                    f.ra,
                    f.rb,
                    f.wide
                );
            }
        }
        for [l, r] in [[0, 1], [2, 3]] {
            let bl = plan.bones[plan.legs[l].foot];
            let br = plan.bones[plan.legs[r].foot];
            assert!((bl.tail.x + br.tail.x).abs() < 1e-4, "{} asymmetric foot", plan.name);
            assert!((bl.tail.y - br.tail.y).abs() < 1e-4);
            assert!((bl.tail.z - br.tail.z).abs() < 1e-4);
        }
        assert!((plan.eyes[0].x + plan.eyes[1].x).abs() < 1e-4, "{} asymmetric eyes", plan.name);
        assert!(plan.mass > 0.0 && plan.mass.is_finite());
        let tb = plan.tail_bones();
        assert!(tb.end <= plan.bones.len(), "{} invalid tail range {tb:?}", plan.name);
        if plan.name == "bobcat" {
            assert!(tb.is_empty(), "bobcat should have a single-bone bobbed tail, got {tb:?}");
        } else {
            assert!(!tb.is_empty(), "{} should have a multi-bone tail", plan.name);
        }
        assert_eq!(plan.gaits.len(), 3);
        for w in plan.gaits.windows(2) {
            assert!(w[1].from > w[0].from);
            assert!(w[1].arch[0] >= w[0].arch[0], "{} bound arch should grow with speed", plan.name);
        }
    }

    #[test]
    fn all_cats_have_valid_proportions_symmetry_and_distinct_sizes() {
        let puma = Plan::puma(1);
        let lion = Plan::lion(1);
        let lioness = Plan::lioness(1);
        let tiger = Plan::tiger(1);
        let white_tiger = Plan::white_tiger(1);
        let leopard = Plan::leopard(1);
        let bobcat = Plan::bobcat(1);

        for cat in [&puma, &lion, &lioness, &tiger, &white_tiger, &leopard, &bobcat] {
            assert_cat_sane(cat);
        }
        assert!(lion.mass > puma.mass && puma.mass > bobcat.mass);
        assert!(lion.shoulder() > puma.shoulder() && puma.shoulder() > bobcat.shoulder());
        assert_eq!(tiger.bones.len(), white_tiger.bones.len());
        assert_eq!(tiger.mass, white_tiger.mass);
        assert!(!tiger.skin.pale && white_tiger.skin.pale);
        assert!(in_tail(bone::TAIL) && !in_tail(bone::CHEST));
    }
}
