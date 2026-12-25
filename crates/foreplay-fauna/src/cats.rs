//! The cats: one body and one head, drawn from measurements, and each cat a
//! set of them. The parts are always the same and in the same order, so that
//! two cats can be mixed by going part of the way from one to the other.
//!
//! Faces are points marked on photographs of each kind (six to eight of them,
//! from the front and from the side) and solved for one shape in millimetres.

use crate::cat_coat::Cat;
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
    /// The corner of the eye at the nose, and the outer one.
    pub slit: [[f32; 3]; 2],
    pub lip: [f32; 3],
    pub corner: [f32; 3],
    pub chin: [f32; 3],
    /// Where the forehead turns up from the bridge, and the top of the head.
    pub brow: [f32; 3],
    pub crown: [f32; 3],
    /// Where the pads of the whiskers and the cheeks reach furthest out.
    pub pad: [f32; 3],
    pub cheek: [f32; 3],
    /// Lowest and furthest back of the jaw.
    pub jaw: [f32; 3],
    /// Middle of the root of the ear, and its tip.
    pub ear: [[f32; 3]; 2],
    /// Width of the ear in ear lengths, and how far round it closes.
    pub cup: [f32; 2],
    /// How far the coat stands off on the cheeks.
    pub fur: f32,
    /// Radius of the eyeball.
    pub ball: f32,
}

impl Face {
    /// The flesh under those places.
    fn rows(&self) -> Vec<Row> {
        let [_, back, top] = self.crown;
        let [_, brow, high] = self.brow;
        let [eye, deep, level] = self.iris;
        let [cheek, side, mid] = self.cheek;
        let [pad, pads, low] = self.pad;
        let [jaw, gone, floor] = self.jaw;
        let [_, front, over] = self.nose[0];
        let f = self.fur;
        let k = eye / 37.0;
        // Radius of the brain case, and what the forehead has under its top.
        let case = 0.50 * (top - f * 0.5 - floor * 0.4);
        let fore = 26.0 * k;
        vec![
            // The brain case under the temple muscles, and the forehead.
            (
                Mid(HEAD),
                [0.0, back - 8.0 * k, top - 0.5 * f - case - 9.0 * k],
                [0.0, 0.55 * back + 0.45 * brow, top - 0.4 * f - case * 0.98],
                case,
                case * 0.96,
                0.98,
                20.0 * k,
            ),
            (
                Mid(HEAD),
                [0.0, 0.5 * (back + brow), top - 4.0 * k - fore],
                [0.0, brow - 14.0 * k, high + 3.0 * k - fore * 0.8],
                fore,
                fore * 0.8,
                1.55,
                20.0 * k,
            ),
            // Brows, well behind the front of the eye.
            (
                Side(HEAD),
                [0.66 * eye, deep - 11.0 * k, level + 17.0 * k],
                [1.30 * eye, deep - 40.0 * k, level + 13.0 * k],
                9.0 * k,
                10.0 * k,
                1.0,
                22.0 * k,
            ),
            // The bridge, flat on top and a little arched, and the short deep
            // muzzle under it.
            (
                Mid(HEAD),
                [0.0, brow - 4.0 * k, high - 20.0 * k],
                [
                    0.0,
                    0.5 * (brow + front) - 3.0 * k,
                    0.55 * high + 0.45 * over - 15.0 * k,
                ],
                18.0 * k,
                16.0 * k,
                1.20,
                18.0 * k,
            ),
            (
                Mid(HEAD),
                [
                    0.0,
                    0.5 * (brow + front) - 3.0 * k,
                    0.55 * high + 0.45 * over - 15.0 * k,
                ],
                [0.0, front - 13.0 * k, over - 13.0 * k],
                16.0 * k,
                15.0 * k,
                1.30,
                16.0 * k,
            ),
            (
                Mid(HEAD),
                [0.0, deep - 14.0 * k, 0.42 * level],
                [0.0, front - 21.0 * k, 0.5 * over + 4.0 * k],
                28.0 * k,
                16.0 * k,
                1.30,
                10.0 * k,
            ),
            // The pads the whiskers grow from.
            (
                Side(HEAD),
                [0.36 * pad, self.lip[1] - 11.5 * k, low + 5.0 * k],
                [pad - 17.5 * k, pads, low + 1.0 * k],
                15.5 * k,
                17.5 * k,
                1.0,
                8.0 * k,
            ),
            (
                Side(HEAD),
                [pad - 16.5 * k, pads, low + 1.0 * k],
                [pad - 14.0 * k, pads - 32.0 * k, low + 7.0 * k],
                16.5 * k,
                19.0 * k,
                1.0,
                14.0 * k,
            ),
            // The upper lip hangs over the lower one back to the corner.
            (
                Side(HEAD),
                [0.62 * pad, pads - 4.0 * k, low - 1.0 * k],
                [
                    self.corner[0] + 1.0 * k,
                    self.corner[1] + 7.0 * k,
                    self.corner[2] + 13.0 * k,
                ],
                14.0 * k,
                12.0 * k,
                1.0,
                9.0 * k,
            ),
            // A firm chin, and the lower jaw to its angle.
            (
                Mid(HEAD),
                [0.0, self.chin[1] - 7.0 * k, self.chin[2] + 12.0 * k],
                [0.0, self.chin[1] - 46.0 * k, self.chin[2] + 18.0 * k],
                11.0 * k,
                17.0 * k,
                1.60,
                3.0 * k,
            ),
            (
                Side(HEAD),
                [0.36 * jaw, self.chin[1] - 30.0 * k, self.chin[2] + 18.0 * k],
                [jaw - 24.0 * k, gone, floor + 24.0 * k],
                16.0 * k,
                24.0 * k - 0.3 * f,
                1.0,
                20.0 * k,
            ),
            // Cheekbones from under the eye to the ear, and the muscle below.
            (
                Side(HEAD),
                [1.02 * eye, deep - 14.0 * k, 0.50 * level],
                [cheek - 24.0 * k, side + 12.0 * k, mid + 10.0 * k],
                15.0 * k,
                23.0 * k - 0.5 * f,
                1.0,
                20.0 * k,
            ),
            (
                Side(HEAD),
                [cheek - 24.0 * k, side + 12.0 * k, mid + 10.0 * k],
                [cheek - 28.0 * k, back + 8.0 * k, mid + 20.0 * k],
                23.0 * k - 0.5 * f,
                27.0 * k - 0.5 * f,
                1.0,
                20.0 * k,
            ),
            (
                Side(HEAD),
                [cheek - 38.0 * k, side, mid - 14.0 * k],
                [jaw - 24.0 * k, gone - 18.0 * k, floor + 30.0 * k],
                30.0 * k - 0.6 * f,
                28.0 * k - 0.6 * f,
                1.0,
                24.0 * k,
            ),
            // Between the pads and the jaw muscle.
            (
                Side(HEAD),
                [0.85 * eye, deep, 0.30 * level],
                [cheek - 41.0 * k, side + 22.0 * k, 0.34 * mid],
                21.0 * k,
                26.0 * k,
                1.0,
                18.0 * k,
            ),
            // The slope from the bridge down to the pads: no hollow under the eye.
            (
                Side(HEAD),
                [0.60 * eye, deep + 4.0 * k, 0.60 * level],
                [0.52 * pad, 0.5 * (pads + front) - 18.0 * k, low + 21.0 * k],
                17.0 * k,
                14.0 * k,
                1.0,
                16.0 * k,
            ),
            // The bare nose, broader than it is high.
            (
                Mid(HEAD),
                [0.0, front - 10.0 * k, over - 11.0 * k],
                [0.0, self.tip[1] - 9.0 * k, self.tip[2] - 3.5 * k],
                11.0 * k,
                9.5 * k,
                1.9,
                9.0 * k,
            ),
            (
                Mid(HEAD),
                [0.0, front - 10.0 * k, over - 19.0 * k],
                [0.0, self.nose[1][1] - 7.0 * k, self.nose[1][2] + 7.0 * k],
                9.0 * k,
                7.0 * k,
                1.1,
                7.0 * k,
            ),
        ]
    }
}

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
    tip: [0.0, 18.4, 27.3],
    nose: [[0.0, 10.1, 31.2], [0.0, 12.3, 8.5]],
    wing: [22.0, 6.1, 27.4],
    iris: [40.7, -70.0, 61.6],
    slit: [[26.1, -49.2, 57.6], [56.5, -83.2, 64.5]],
    lip: [0.0, 9.8, -3.3],
    corner: [32.2, -34.1, -20.8],
    chin: [0.0, -6.1, -38.0],
    brow: [0.0, -68.1, 95.9],
    crown: [0.0, -158.3, 107.8],
    pad: [48.6, -14.9, 4.7],
    cheek: [84.3, -101.5, 0.9],
    jaw: [50.6, -103.4, -39.6],
    ear: [[57.0, -150.0, 84.0], [78.0, -178.0, 150.0]],
    cup: [0.40, 2.2],
    fur: 8.0,
    ball: 16.5,
};

/// The others from six to eight photographs each, in the same way.
pub(crate) const LIONESS: Face = Face {
    tip: [0.0, 35.1, 50.3],
    nose: [[0.0, 21.6, 58.5], [0.0, 25.2, 11.0]],
    wing: [42.0, 3.7, 46.3],
    iris: [66.7, -117.7, 106.9],
    slit: [[45.4, -89.5, 100.0], [89.9, -127.3, 110.6]],
    lip: [0.0, 18.9, -17.3],
    corner: [57.6, -68.7, -56.3],
    chin: [0.0, 8.0, -76.0],
    brow: [0.0, -138.8, 155.1],
    crown: [0.0, -241.4, 179.5],
    pad: [73.8, -34.2, 2.0],
    cheek: [134.3, -156.8, -1.8],
    jaw: [83.0, -169.4, -81.1],
    ear: [[107.6, -215.3, 112.3], [159.1, -252.7, 191.9]],
    cup: [0.54, 2.3],
    fur: 11.0,
    ball: 23.4,
};

pub(crate) const LION: Face = Face {
    tip: [0.0, 35.2, 63.6],
    nose: [[0.0, 17.6, 71.9], [0.0, 22.3, 17.9]],
    wing: [55.0, -1.6, 56.8],
    iris: [87.0, -133.2, 143.0],
    slit: [[62.7, -108.0, 133.4], [113.5, -148.3, 147.7]],
    lip: [0.0, 23.1, -17.9],
    corner: [66.1, -96.3, -78.6],
    chin: [0.0, 10.8, -105.8],
    brow: [0.0, -163.1, 218.4],
    crown: [0.0, -293.7, 236.8],
    pad: [90.7, -30.2, -8.6],
    cheek: [152.1, -221.2, 13.8],
    jaw: [108.2, -221.3, -122.3],
    ear: [[138.9, -306.9, 153.4], [221.7, -347.9, 236.8]],
    cup: [0.54, 2.3],
    fur: 12.0,
    ball: 28.3,
};

pub(crate) const TIGER: Face = Face {
    tip: [0.0, 42.2, 61.3],
    nose: [[0.0, 27.4, 58.8], [0.0, 31.3, 19.2]],
    wing: [41.9, 1.0, 44.8],
    iris: [73.2, -118.9, 122.9],
    slit: [[51.5, -104.8, 105.0], [98.6, -136.2, 123.0]],
    lip: [0.0, 27.2, -8.9],
    corner: [55.3, -87.0, -66.5],
    chin: [0.0, 8.0, -68.4],
    brow: [0.0, -132.0, 171.2],
    crown: [0.0, -259.1, 214.6],
    pad: [89.3, -20.8, 12.1],
    cheek: [182.0, -188.0, 12.4],
    jaw: [91.0, -186.0, -92.4],
    ear: [[108.0, -252.0, 156.0], [178.0, -296.0, 254.0]],
    cup: [0.54, 2.3],
    fur: 14.0,
    ball: 25.2,
};

pub(crate) const LEOPARD: Face = Face {
    tip: [0.0, 21.1, 38.7],
    nose: [[0.0, 11.4, 38.3], [0.0, 14.0, 8.7]],
    wing: [28.3, -1.9, 31.3],
    iris: [47.6, -77.6, 77.4],
    slit: [[30.7, -53.5, 70.5], [67.4, -86.1, 80.6]],
    lip: [0.0, 15.0, -13.3],
    corner: [36.2, -43.7, -46.3],
    chin: [0.0, 4.5, -64.0],
    brow: [0.0, -88.2, 119.5],
    crown: [0.0, -185.0, 135.1],
    pad: [56.3, -13.7, -8.5],
    cheek: [101.0, -134.8, 10.7],
    jaw: [59.2, -120.9, -59.5],
    ear: [[76.6, -174.0, 86.0], [113.3, -204.6, 143.2]],
    cup: [0.52, 2.3],
    fur: 9.0,
    ball: 19.1,
};

pub(crate) const BOBCAT: Face = Face {
    tip: [0.0, 12.2, 29.7],
    nose: [[0.0, 5.4, 27.8], [0.0, 7.2, 7.2]],
    wing: [14.2, 2.2, 22.1],
    iris: [33.6, -48.9, 46.4],
    slit: [[17.7, -33.6, 41.7], [47.3, -57.0, 49.3]],
    lip: [0.0, 4.0, -2.8],
    corner: [29.5, -24.4, -17.2],
    chin: [0.0, -19.7, -36.8],
    brow: [0.0, -47.9, 76.2],
    crown: [0.0, -118.5, 87.1],
    pad: [42.1, -13.0, 2.6],
    cheek: [82.0, -96.0, -8.0],
    jaw: [41.8, -85.3, -36.7],
    ear: [[47.0, -114.0, 70.0], [72.0, -136.0, 136.0]],
    cup: [0.42, 2.2],
    fur: 9.0,
    ball: 15.5,
};

const PUMA_BUILD: Build = Build {
    leg: 1.0,
    long: 1.0,
    deep: 1.0,
    wide: 1.0,
    neck: 1.0,
    limb: 1.0,
    paw: 1.0,
    rump: 0.0,
    poll: [0.804, 0.653],
    lean: 0.34,
    slack: 1.0,
    tail: [0.84, 0.036],
};

const LION_BUILD: Build = Build {
    deep: 1.10,
    wide: 1.04,
    neck: 1.30,
    limb: 1.12,
    paw: 1.18,
    rump: -0.03,
    poll: [0.812, 0.640],
    lean: 0.34,
    slack: 0.9,
    tail: [0.72, 0.026],
    ..PUMA_BUILD
};

const LIONESS_BUILD: Build = Build {
    deep: 1.05,
    wide: 0.98,
    neck: 1.10,
    limb: 1.05,
    paw: 1.10,
    poll: [0.785, 0.660],
    ..LION_BUILD
};

const TIGER_BUILD: Build = Build {
    leg: 0.94,
    long: 1.08,
    deep: 1.09,
    wide: 1.06,
    neck: 1.25,
    limb: 1.18,
    paw: 1.25,
    poll: [0.780, 0.700],
    lean: 0.34,
    slack: 1.1,
    tail: [0.74, 0.034],
    ..PUMA_BUILD
};

const LEOPARD_BUILD: Build = Build {
    leg: 0.95,
    long: 1.06,
    deep: 1.03,
    neck: 1.16,
    limb: 1.08,
    paw: 1.10,
    poll: [0.745, 0.700],
    lean: 0.34,
    slack: 0.8,
    tail: [0.88, 0.030],
    ..PUMA_BUILD
};

const BOBCAT_BUILD: Build = Build {
    leg: 1.06,
    long: 0.90,
    deep: 0.97,
    wide: 1.0,
    neck: 1.06,
    limb: 1.0,
    paw: 1.05,
    rump: 0.05,
    poll: [0.850, 0.560],
    lean: 0.34,
    slack: 0.7,
    tail: [0.24, 0.034],
};

/// Flesh of the trunk and the legs.
#[rustfmt::skip]
const FLESH: &[Row] = &[
    (Mid(CHEST), [0.0, 0.510, 0.328], [0.0, 0.512, 0.034], 0.142, 0.150, 0.76, 0.08),
    (Mid(CHEST), [0.0, 0.632, 0.260], [0.0, 0.632, 0.000], 0.056, 0.056, 0.95, 0.09),
    (Mid(CHEST), [0.0, 0.505, 0.418], [0.0, 0.450, 0.237], 0.098, 0.090, 0.95, 0.10),
    (Mid(LOIN), [0.0, 0.512, 0.034], [0.0, 0.565, -0.282], 0.150, 0.116, 0.82, 0.05),
    (Mid(LOIN), [0.0, 0.630, 0.000], [0.0, 0.658, -0.282], 0.056, 0.064, 1.15, 0.08),
    (Mid(PELVIS), [0.0, 0.565, -0.282], [0.0, 0.575, -0.446], 0.118, 0.104, 0.98, 0.05),
    (Mid(PELVIS), [0.0, 0.640, -0.282], [0.0, 0.605, -0.469], 0.082, 0.070, 1.15, 0.08),
    // Loose skin between the chest and the arm.
    (Side(CHEST), [0.050, 0.462, 0.318], [0.070, 0.425, 0.225], 0.058, 0.058, 0.90, 0.10),
    // The muscles of the shoulder and the thigh, over the blade and the hip.
    (Fore(0), [0.050, 0.645, 0.186], [0.082, 0.500, 0.339], 0.058, 0.070, 0.62, 0.08),
    (Fore(0), [0.070, 0.545, 0.169], [0.092, 0.415, 0.254], 0.066, 0.058, 0.68, 0.07),
    (Fore(1), [0.085, 0.490, 0.350], [0.093, 0.385, 0.282], 0.060, 0.054, 0.84, 0.07),
    (Fore(2), [0.093, 0.395, 0.277], [0.090, 0.270, 0.316], 0.053, 0.044, 0.92, 0.06),
    (Fore(2), [0.090, 0.270, 0.316], [0.086, 0.140, 0.339], 0.043, 0.036, 1.00, 0.01),
    (Fore(3), [0.086, 0.140, 0.339], [0.084, 0.052, 0.364], 0.037, 0.034, 1.12, 0.01),
    (Hind(1), [0.066, 0.585, -0.350], [0.084, 0.425, -0.288], 0.112, 0.078, 0.70, 0.11),
    (Hind(1), [0.070, 0.540, -0.446], [0.094, 0.360, -0.415], 0.086, 0.060, 0.76, 0.09),
    // The calf.
    (Hind(2), [0.086, 0.395, -0.350], [0.088, 0.255, -0.470], 0.066, 0.032, 0.80, 0.08),
    (Hind(2), [0.086, 0.405, -0.290], [0.088, 0.300, -0.435], 0.060, 0.041, 0.86, 0.09),
    (Hind(2), [0.092, 0.300, -0.435], [0.088, 0.205, -0.529], 0.039, 0.028, 0.92, 0.02),
    (Hind(3), [0.088, 0.214, -0.547], [0.086, 0.125, -0.497], 0.024, 0.028, 0.90, 0.02),
    (Hind(3), [0.088, 0.200, -0.522], [0.086, 0.052, -0.454], 0.029, 0.032, 1.10, 0.02),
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
        let behind = (0.5 - z * 1.6).clamp(0.0, 1.0);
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
    fn tail(&self) -> Vec<Vec3> {
        let root = Vec3::from_array(self.at([0.0, 0.622, -0.497]));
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

/// What else tells one cat from another.
struct Kind {
    name: &'static str,
    who: Cat,
    sight: AnimalEye,
    face: Face,
    build: Build,
    /// Metres at the shoulder over what it is drawn at.
    size: f32,
    /// Kilograms at that size.
    mass: f32,
    /// How clearly its muscles show.
    lean: f32,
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
                size: 1.0,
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
                size: 1.62,
                mass: 190.0,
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
                sight: AnimalEye::Lion,
                face: LIONESS,
                build,
                size: 1.45,
                mass: 130.0,
                lean: 0.38,
            },
        )
    }

    /// A tiger.
    pub fn tiger(seed: u64) -> Self {
        let build = TIGER_BUILD;
        Self::cat(
            seed,
            &Kind {
                name: "tiger",
                who: Cat::Tiger,
                sight: AnimalEye::Tiger,
                face: TIGER,
                build,
                size: 1.38,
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
                size: 0.95,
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
                size: 0.63,
                mass: 10.0,
                lean: 0.26,
            },
        )
    }

    fn cat(seed: u64, c: &Kind) -> Self {
        let (f, b) = (&c.face, &c.build);
        // The face in millimetres, carried by an animal drawn at one size.
        let mm = 0.001 / c.size;
        let back = Self::poll(f);
        let mut skull = Skull {
            rows: &[],
            big: mm,
            tip: [back[1], back[2]],
            nose: b.poll,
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
        let mid = nape(0.52, 0.004);
        let mut flesh = b.rows();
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
                (Mid(NECK), nape(0.30, -0.050), nape(0.75, -0.040), 0.128),
            ] {
                flesh.push((on, p, q, r, r, 0.86, 0.08));
            }
        }
        // Loose skin under the belly.
        let sag = 0.052 * b.slack * b.deep;
        flesh.push((
            Mid(LOIN),
            b.at([0.0, 0.418, -0.023]),
            b.at([0.0, 0.452, -0.215]),
            sag,
            sag * 0.7,
            1.0,
            0.09,
        ));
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
        flesh.extend(f.rows().iter().map(set));
        // The ruff that makes a tiger's face so broad.
        if c.who == Cat::Tiger {
            flesh.push(set(&(
                Side(HEAD),
                [118.0, -235.0, 14.0],
                [110.0, -245.0, -62.0],
                55.0,
                48.0,
                1.0,
                40.0,
            )));
        }
        // And a bobcat's, that hangs down beside the chin.
        if c.who == Cat::Bobcat {
            flesh.push(set(&(
                Side(HEAD),
                [60.0, -112.0, 8.0],
                [54.0, -108.0, -50.0],
                32.0,
                24.0,
                1.0,
                22.0,
            )));
        }
        // The fur of the tip was measured with the ear.
        let tall = match c.who {
            Cat::Puma => 0.92,
            Cat::Bobcat => 0.66,
            _ => 0.86,
        };
        let tail = b.tail();
        let gaze = [0.40, 0.05, 0.91];
        let far = 1.6 * f.ball;
        let eye = [
            f.iris[0] - gaze[0] * far,
            f.iris[1] - gaze[2] * far,
            f.iris[2] - gaze[1] * far,
        ];
        let mut plan = Self::pawed(
            seed,
            Sheet {
                name: c.name,
                coat: Wild::Cat(c.who),
                sight: c.sight,
                spine: [
                    b.at([0.0, 0.655, -0.282]),
                    b.at([0.0, 0.624, 0.011]),
                    chest,
                    mid,
                    poll,
                    skull.at(f.tip),
                ],
                rump: b.at([0.0, 0.615, -0.480]),
                // Its root lies in the fur of the head, not on it.
                ear: [
                    skull.at([0, 1, 2].map(|i| f.ear[0][i] - 0.24 * (f.ear[1][i] - f.ear[0][i]))),
                    skull.at([0, 1, 2].map(|i| f.ear[0][i] + tall * (f.ear[1][i] - f.ear[0][i]))),
                ],
                ear_cup: [0.80 * f.cup[0], f.cup[1]],
                tail: [tail[0].into(), tail[1].into()],
                fore: [
                    b.at([0.044, 0.672, 0.169]),
                    b.at([0.084, 0.512, 0.385]),
                    b.at([0.095, 0.370, 0.248]),
                    b.at([0.086, 0.140, 0.339]),
                    b.at([0.084, 0.046, 0.368]),
                    b.at([0.084, 0.0, 0.452]),
                ],
                hind: [
                    b.at([0.064, 0.590, -0.412]),
                    b.at([0.100, 0.408, -0.254]),
                    b.at([0.088, 0.205, -0.536]),
                    b.at([0.086, 0.044, -0.450]),
                    b.at([0.086, 0.0, -0.366]),
                ],
                sole: false,
                paws: [
                    Paw {
                        toes: 4,
                        wide: 0.104 * b.paw,
                        toe: 0.0200 * b.paw,
                        claw: 0.0,
                    },
                    Paw {
                        toes: 4,
                        wide: 0.092 * b.paw,
                        toe: 0.0186 * b.paw,
                        claw: 0.0,
                    },
                ],
                flesh: &[],
                head: flesh,
                mouth: skull.at([0.0, f.lip[1] - 14.0, f.lip[2] - 6.0]),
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
                    0.0014 / c.size * f.iris[0] / 37.0,
                ),
                eye: skull.at(eye),
                eye_radius: f.ball * mm,
                gaze,
                mass: c.mass / c.size.powi(3),
                lean: c.lean,
                ribs: 13,
                whiskers: (
                    skull.at([0.0, f.pad[1] + 8.0, f.pad[2]]),
                    3.0 * f.pad[0] * mm,
                ),
                easy: [0.16, 0.06, -0.12],
                graze: [1.10, 0.60, -0.70],
                bow: 3.2,
                flag: 0.35,
                gaits: gaits(),
                size: c.size,
                dog: None,
            },
        );
        plan.long_tail(&tail, b.tail[1]);
        plan
    }

    /// The bones and flesh of a tail that bends in more than one place. The
    /// first bone is [`bone::TAIL`]; the others come after the legs.
    /// Where the neck takes hold of the head.
    pub(crate) fn poll(f: &Face) -> [f32; 3] {
        [0.0, f.crown[1] - 0.38 * f.iris[0], 0.55 * f.crown[2]]
    }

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
            // Four pieces to a bone, on a smooth bow through its joints.
            let r = |t: f32| root * k * (1.0 - 0.36 * t / n as f32);
            let [p, q] = [line[i.saturating_sub(1)] * k, line[(i + 2).min(n)] * k];
            let bow = |t: f32| {
                let c = 2.0 * p - 5.0 * a + 4.0 * b - q;
                a + 0.5 * t * ((b - p) + t * (c + t * (3.0 * (a - b) + q - p)))
            };
            for j in 0..4 {
                let [s, e] = [j, j + 1].map(|j| j as f32 / 4.0);
                let (ra, rb) = (r(i as f32 + s), r(i as f32 + e));
                self.flesh.push(Flesh {
                    bone: on,
                    a: bow(s),
                    b: bow(e),
                    ra,
                    rb,
                    wide: 1.0,
                    soft: 0.02 * k,
                });
            }
        }
    }

    /// The bones of a long tail after the first.
    pub(crate) fn tail_bones(&self) -> std::ops::Range<usize> {
        self.legs[3].foot + 1..self.bones.len()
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
            arch: [0.42, 0.93],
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
