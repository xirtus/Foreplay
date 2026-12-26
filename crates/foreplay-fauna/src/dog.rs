//! Dogs. Every one is the wolf's sheet, changed by the dials of its breed: the
//! legs, trunk, neck and tail are stretched, and the head is laid anew on a
//! skull whose muzzle, stop, crown and lips have dials of their own.
//!
//! Shoulder heights are the means of dogs measured at shows (Sutter and others
//! 2008, 42 breeds). The head of the Labrador was solved from marks on seven
//! photographs (`tools/marks/labrador.json`): half as far from the nose to the
//! eyes again as between the eyes, a nose pad 0.6 and lips 1.0 times as wide as
//! that. The rest of the dials move away from it.

use crate::breed::{Breed, Dials};
use crate::coat::smooth;
use crate::paws::{On, Row, Sheet, Skull};
use crate::plan::{Plan, bone::*};
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

pub const LABRADOR: Breed = Breed {
    name: "Labrador retriever",
    dials: &[
        ("size.height", 0.47),
        ("body.wide", 0.35),
        ("body.tuck", 0.0),
        ("leg.thick", 0.2),
        // High and round over the eyes, on a side photograph.
        ("head.dome", 1.0),
        ("ear.hang", 0.8),
        ("ear.long", -0.15),
        ("tail.thick", 0.3),
        ("coat.long", -0.55),
    ],
    picks: &[("coat.colour", "yellow")],
};

pub const GERMAN_SHEPHERD: Breed = Breed {
    name: "German shepherd",
    dials: &[
        ("size.height", 0.63),
        ("body.long", 0.4),
        ("body.tuck", 0.1),
        ("body.deep", 0.35),
        ("leg.long", -0.06),
        ("neck.thick", 0.55),
        ("head.wide", -0.12),
        ("head.stop", -0.4),
        ("muzzle.long", 0.25),
        ("muzzle.wide", -0.4),
        ("lip.hang", -0.7),
        ("ear.hang", -1.0),
        ("ear.long", 0.0),
        ("ear.wide", -0.75),
        ("tail.long", 0.2),
        ("tail.thick", 0.9),
        ("tail.high", -0.35),
        ("coat.long", 0.2),
    ],
    picks: &[
        ("coat.colour", "tan"),
        ("coat.pattern", "saddle"),
        ("eye.colour", "brown"),
    ],
};

pub const HUSKY: Breed = Breed {
    name: "Siberian husky",
    dials: &[
        ("size.height", 0.46),
        ("body.long", -0.05),
        ("body.tuck", 0.1),
        ("neck.thick", 0.75),
        ("head.wide", 0.0),
        ("head.stop", -0.1),
        ("muzzle.long", -0.1),
        ("muzzle.wide", -0.5),
        ("lip.hang", -0.85),
        ("ear.hang", -1.0),
        ("ear.long", -0.5),
        ("ear.wide", -0.35),
        ("tail.long", 0.05),
        ("tail.thick", 1.0),
        ("tail.high", 0.7),
        ("tail.curl", 0.5),
        ("coat.long", 0.35),
    ],
    picks: &[
        ("coat.colour", "white"),
        ("coat.pattern", "mask"),
        ("eye.colour", "blue"),
    ],
};

pub const DACHSHUND: Breed = Breed {
    name: "dachshund",
    dials: &[
        ("size.height", -0.74),
        ("body.long", 0.57),
        ("body.deep", 0.3),
        ("body.wide", 0.1),
        ("body.tuck", 0.0),
        ("leg.long", -0.85),
        ("leg.thick", 0.35),
        ("neck.long", 0.2),
        ("head.big", 0.65),
        ("head.wide", -0.5),
        ("head.stop", -0.8),
        ("muzzle.long", 0.75),
        ("muzzle.wide", -0.5),
        ("muzzle.deep", -0.55),
        ("lip.hang", -0.4),
        ("ear.hang", 1.0),
        ("ear.long", 0.45),
        ("ear.wide", 0.2),
        ("tail.long", -0.4),
        ("tail.thick", -0.6),
        ("coat.long", -0.85),
    ],
    picks: &[
        ("coat.colour", "rust"),
        ("coat.pattern", "points"),
        ("eye.colour", "warm"),
    ],
};

pub const GREYHOUND: Breed = Breed {
    name: "greyhound",
    dials: &[
        ("size.height", 0.76),
        ("body.long", 0.1),
        ("body.deep", 1.0),
        ("body.wide", -0.7),
        ("body.tuck", 1.0),
        ("leg.long", 0.3),
        ("leg.thick", -0.7),
        ("neck.long", 1.0),
        ("neck.thick", -1.0),
        ("head.big", -0.55),
        ("head.wide", -1.0),
        ("head.stop", -1.0),
        ("muzzle.long", 0.95),
        ("muzzle.wide", -1.0),
        ("muzzle.deep", -0.9),
        ("lip.hang", -0.8),
        ("ear.hang", -0.3),
        ("ear.long", -0.3),
        ("ear.wide", -0.8),
        ("tail.long", 0.6),
        ("tail.thick", -0.9),
        ("tail.high", -0.5),
        ("coat.long", -1.0),
    ],
    picks: &[("coat.colour", "fawn"), ("eye.colour", "warm")],
};

/// Low, broad and wrinkled, with a jaw that stands out under a short nose.
pub const BULLDOG: Breed = Breed {
    name: "English bulldog",
    dials: &[
        ("size.height", -0.10),
        ("body.long", -0.35),
        ("body.deep", 0.5),
        ("body.wide", 1.0),
        ("body.tuck", 0.5),
        ("leg.long", -0.22),
        ("leg.thick", 0.7),
        ("neck.long", -0.8),
        ("neck.thick", 0.9),
        ("head.big", 0.9),
        ("head.wide", 1.0),
        ("head.stop", 0.8),
        ("muzzle.long", -0.85),
        ("muzzle.wide", 0.7),
        ("muzzle.deep", 0.6),
        ("lip.hang", 1.0),
        ("ear.hang", -0.1),
        ("ear.long", -0.95),
        ("ear.wide", -0.2),
        ("tail.long", -1.0),
        ("tail.high", -0.6),
        ("coat.long", -0.8),
    ],
    picks: &[
        ("coat.colour", "white"),
        ("coat.pattern", "pied"),
        ("eye.colour", "heavy"),
    ],
};

/// Every breed that has been laid over photographs.
pub const ALL: &[Breed] = &[
    LABRADOR,
    GERMAN_SHEPHERD,
    HUSKY,
    DACHSHUND,
    GREYHOUND,
    BULLDOG,
];

/// How an ear leaves the head and where it falls. The leaf turns over between
/// `at - soft` and `at + soft` of its length.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fold {
    /// The way it leaves the head on the left, and the way it falls.
    pub up: Vec3,
    pub down: Vec3,
    /// The way its inside faces at the root.
    pub open: Vec3,
    pub at: f32,
    pub soft: f32,
    /// Along the leaf, on the drawn animal.
    pub long: f32,
    /// Half its width at the widest, over its length.
    pub half: f32,
}

/// Where the dark of a coat of two colours lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dark {
    /// On the back, the muzzle and the crown.
    Saddle,
    /// All over the upper half, and a cap that leaves the face white.
    Mask,
    /// Patches on white: over the eyes and ears, on the back.
    Pied,
    /// All over, but for the brows, the sides of the muzzle, the breast and
    /// the feet.
    Points,
}

/// What a dog wears, and where on its skull, in the skull's millimetres.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Look {
    pub skull: Skull,
    pub eye: Vec3,
    /// Half the width of the nose pad, and its top and bottom.
    pub nose: [f32; 3],
    /// How far ahead the corner of the mouth is, and how far down.
    pub corner: [f32; 2],
    /// How much of that the lips have fallen soon beside the nose.
    pub flews: f32,
    pub fold: Option<Fold>,
    /// How wide the skull of a wrinkled face is.
    pub folds: Option<f32>,
    /// How high its elbows are, on the drawn animal.
    pub elbow: f32,
    /// The hair of the back, on the drawn animal, in metres.
    pub long: f32,
    pub back: Vec3,
    pub pale: Vec3,
    pub ears: Vec3,
    /// The dark over the rest, and its colour.
    pub dark: Option<(Dark, Vec3)>,
    /// Nose, lips and rims of the eyes.
    pub bare: Vec3,
    pub iris: AnimalEye,
}

impl Look {
    /// A place deep in the skull, from which the creases are seen.
    pub(crate) fn inside(&self) -> Vec3 {
        vec3(0.0, 25.0, self.eye.z - 34.0)
    }

    /// How far a place on the skin is from the nearest crease, and how deep
    /// that one is, millimetres.
    pub(crate) fn crease(&self, m: Vec3) -> (f32, f32) {
        let from = self.inside();
        let to = m - from;
        let far = to.length();
        let mut near = (f32::MAX, 0.0);
        for (deep, line) in self.creases() {
            for w in line.windows(2) {
                let [a, b] = [w[0], w[1]].map(|p| (p - from).normalize());
                let d = to / far;
                let t = ((d - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
                let away = d.distance(a + (b - a) * t) * far;
                if away < near.0 {
                    near = (away, deep);
                }
            }
        }
        near
    }

    /// The creases of a wrinkled face on its left side, and how deep each is
    /// in millimetres: behind and before the roll over the nose, between the
    /// brows, down the cheek, and under the eye.
    pub(crate) fn creases(&self) -> Vec<(f32, Vec<Vec3>)> {
        let Some(c) = self.folds else {
            return Vec::new();
        };
        let b = |back: f32| self.eye.z - 3.0 - back;
        let line = |deep: f32, all: &[[f32; 3]]| {
            let line = all.iter();
            (
                deep,
                line.map(|&[x, back, y]| vec3(x * c, y, b(back))).collect(),
            )
        };
        vec![
            line(
                10.0,
                &[
                    [0.0, -1.0, 56.0],
                    [13.0, -1.0, 52.0],
                    [24.0, 1.0, 37.0],
                    [37.0, 4.0, 18.0],
                    [50.0, 6.0, 4.0],
                    [52.0, 9.0, -16.0],
                    [47.0, 11.0, -36.0],
                ],
            ),
            line(
                7.0,
                &[
                    [0.0, -15.0, 53.0],
                    [16.0, -15.0, 50.0],
                    [28.0, -13.0, 35.0],
                    [35.0, -12.0, 14.0],
                    [40.0, -11.0, -4.0],
                ],
            ),
            line(
                6.5,
                &[
                    [5.0, 5.0, 74.0],
                    [12.0, 5.0, 85.0],
                    [26.0, 7.0, 91.0],
                    [40.0, 14.0, 90.0],
                    [54.0, 26.0, 82.0],
                ],
            ),
            line(
                5.0,
                &[
                    [6.0, 14.0, 92.0],
                    [18.0, 16.0, 97.0],
                    [32.0, 22.0, 97.0],
                    [46.0, 34.0, 90.0],
                ],
            ),
            line(
                7.0,
                &[
                    [48.0, 14.0, 42.0],
                    [58.0, 20.0, 22.0],
                    [60.0, 24.0, 0.0],
                    [54.0, 24.0, -24.0],
                ],
            ),
        ]
    }
}

/// `at` for 0, and `low` and `high` at the ends of the dial, by steps of the
/// same share.
pub(crate) fn span(d: f32, low: f32, at: f32, high: f32) -> f32 {
    let end = if d < 0.0 { low } else { high };
    at * (end / at).powf(d.abs())
}

impl Plan {
    /// A dog of these dials.
    pub fn dog(dials: &Dials, seed: u64) -> Self {
        Self::pawed(seed, sheet(dials))
    }

    pub fn bulldog(seed: u64) -> Self {
        Self::dog(&(&BULLDOG).into(), seed)
    }

    pub fn dachshund(seed: u64) -> Self {
        Self::dog(&(&DACHSHUND).into(), seed)
    }

    pub fn german_shepherd(seed: u64) -> Self {
        Self::dog(&(&GERMAN_SHEPHERD).into(), seed)
    }

    pub fn greyhound(seed: u64) -> Self {
        Self::dog(&(&GREYHOUND).into(), seed)
    }

    pub fn husky(seed: u64) -> Self {
        Self::dog(&(&HUSKY).into(), seed)
    }

    pub fn labrador(seed: u64) -> Self {
        Self::dog(&(&LABRADOR).into(), seed)
    }
}

/// The trunk of a dog of middling build and that of a sighthound: height, place
/// along the body, radius, and width over depth. Read off side photographs of
/// standing dogs, less the hair, and as even as they are.
#[rustfmt::skip]
const TRUNK: [(usize, [[f32; 4]; 2]); 14] = [
    (CHEST, [[0.547, 0.320, 0.117, 0.800], [0.575, 0.286, 0.073, 0.660]]),
    (CHEST, [[0.577, 0.271, 0.165, 0.700], [0.554, 0.239, 0.126, 0.580]]),
    (CHEST, [[0.586, 0.222, 0.182, 0.660], [0.566, 0.197, 0.174, 0.520]]),
    (CHEST, [[0.588, 0.178, 0.181, 0.650], [0.575, 0.179, 0.190, 0.500]]),
    (CHEST, [[0.592, 0.129, 0.174, 0.660], [0.575, 0.130, 0.190, 0.500]]),
    (CHEST, [[0.603, 0.069, 0.165, 0.680], [0.581, 0.084, 0.184, 0.510]]),
    (LOIN, [[0.614, 0.009, 0.160, 0.700], [0.596, 0.037, 0.170, 0.530]]),
    (LOIN, [[0.627, -0.051, 0.152, 0.720], [0.622, -0.021, 0.148, 0.570]]),
    (LOIN, [[0.639, -0.111, 0.146, 0.750], [0.641, -0.079, 0.132, 0.630]]),
    (PELVIS, [[0.651, -0.171, 0.136, 0.790], [0.658, -0.137, 0.112, 0.720]]),
    (PELVIS, [[0.660, -0.231, 0.125, 0.820], [0.665, -0.207, 0.095, 0.820]]),
    (PELVIS, [[0.665, -0.285, 0.104, 0.840], [0.655, -0.276, 0.085, 0.880]]),
    (PELVIS, [[0.665, -0.334, 0.078, 0.860], [0.636, -0.341, 0.066, 0.920]]),
    (PELVIS, [[0.660, -0.373, 0.051, 0.880], [0.616, -0.378, 0.041, 0.900]]),
];

/// The body of a dog of middling build, before its dials.
#[rustfmt::skip]
const FLESH: &[Row] = &[
    // The neck grows out of the breast.
    (Mid(CHEST), [0.0, 0.630, 0.190], [0.0, 0.685, 0.300], 0.134, 0.126, 0.72, 0.055),
    (Mid(NECK), [0.0, 0.688, 0.322], [0.0, 0.762, 0.430], 0.134, 0.112, 0.88, 0.045),
    (Mid(NAPE), [0.0, 0.762, 0.430], [0.0, 0.826, 0.540], 0.112, 0.078, 0.95, 0.020),
    // Shoulder, upper arm and forearm.
    (Fore(0), [0.052, 0.665, 0.165], [0.074, 0.570, 0.245], 0.076, 0.066, 0.60, 0.090),
    (Fore(1), [0.074, 0.570, 0.250], [0.084, 0.450, 0.200], 0.066, 0.058, 0.70, 0.080),
    (Fore(1), [0.066, 0.600, 0.150], [0.082, 0.470, 0.190], 0.070, 0.056, 0.62, 0.080),
    (Fore(2), [0.084, 0.450, 0.195], [0.080, 0.310, 0.215], 0.054, 0.040, 0.84, 0.020),
    (Fore(2), [0.080, 0.310, 0.215], [0.077, 0.175, 0.232], 0.040, 0.032, 0.92, 0.004),
    (Fore(3), [0.077, 0.175, 0.232], [0.076, 0.050, 0.255], 0.031, 0.029, 1.00, 0.006),
    // The thigh tapers evenly into the shin.
    (Hind(1), [0.046, 0.620, -0.335], [0.066, 0.480, -0.305], 0.108, 0.082, 0.50, 0.080),
    (Hind(1), [0.056, 0.560, -0.365], [0.074, 0.430, -0.345], 0.074, 0.044, 0.54, 0.070),
    (Hind(2), [0.070, 0.480, -0.305], [0.080, 0.350, -0.375], 0.078, 0.052, 0.66, 0.050),
    (Hind(2), [0.080, 0.350, -0.375], [0.080, 0.215, -0.462], 0.051, 0.031, 0.82, 0.020),
    (Hind(2), [0.083, 0.350, -0.430], [0.080, 0.225, -0.488], 0.016, 0.016, 0.80, 0.030),
    (Hind(3), [0.080, 0.222, -0.478], [0.078, 0.120, -0.452], 0.026, 0.025, 0.90, 0.020),
    (Hind(3), [0.080, 0.215, -0.464], [0.078, 0.050, -0.425], 0.029, 0.027, 1.00, 0.006),
    // The fold of the flank, from the belly to the knee.
    (Hind(1), [0.036, 0.575, -0.170], [0.056, 0.480, -0.262], 0.034, 0.036, 0.70, 0.100),
];

/// The height of a wolf's withers on its sheet.
const WITHERS: f32 = 0.775;
/// Under this height it is all leg.
const ELBOW: f32 = 0.47;

fn sheet(d: &Dials) -> Sheet {
    let g = |name: &str| d.get(name);
    let mut s = crate::wolf::sheet(false);
    s.name = "dog";
    s.coat = Wild::Dog;

    // The trunk and the legs.
    let leg = span(g("leg.long"), 0.38, 0.90, 1.12);
    let thick = span(g("leg.thick"), 0.72, 1.12, 1.50);
    let long = span(g("body.long"), 0.86, 0.96, 1.18);
    let deep = span(g("body.deep"), 0.85, 1.0, 1.18);
    let wide = span(g("body.wide"), 0.80, 1.08, 1.45);
    let tuck = g("body.tuck");
    let neck = span(g("neck.thick"), 0.62, 0.90, 1.20);
    // A slender neck still grows out of the breast.
    let base = neck.powf(0.35);
    let reach = span(g("neck.long"), 0.75, 1.16, 1.40);
    let drop = ELBOW * (1.0 - leg);
    let put = |p: [f32; 3]| {
        let y = if p[1] < ELBOW {
            p[1] * leg
        } else {
            p[1] - drop
        };
        [p[0], y, p[2] * long]
    };
    // Paws keep their length however short the leg is.
    let limb = |p: [f32; 3], over: f32| {
        let q = put(p);
        let low = smooth(0.12, 0.02, p[1]);
        let out = p[0] * (1.0 + 0.5 * (wide - 1.0));
        [out, q[1] + (p[1] - q[1]) * low, over * long + (p[2] - over)]
    };
    let [front, back] = [0.200, -0.380];
    s.fore = s.fore.map(|p| limb(p, front));
    s.hind = s.hind.map(|p| limb(p, back));
    // Without its ruff the neck stands up more steeply than a wolf's.
    // A sighthound's grows out higher, close over its shoulders.
    let sight = tuck.max(0.0);
    let nape = put(s.spine[2]);
    let on_neck = |p: [f32; 3]| {
        let q = put(p);
        let (y, z) = (q[1] - nape[1], q[2] - nape[2]);
        let (s, c) = 0.30f32.sin_cos();
        [
            q[0],
            nape[1] + (c * y + s * z) * reach + 0.030 * sight,
            nape[2] + (c * z - s * y) * reach - 0.030 * sight,
        ]
    };
    let poll = on_neck(s.spine[4]);
    for i in 0..5 {
        s.spine[i] = if i < 3 {
            put(s.spine[i])
        } else {
            on_neck(s.spine[i])
        };
    }
    // The pelvis ends inside the shorter rump of a dog.
    s.rump = put([0.0, 0.676, -0.424]);
    // The shortest necks reach the ground only with the shoulders let down.
    s.bow += 1.5 * (-g("neck.long") - 0.5).max(0.0);
    // Lean below the elbow and the knee. Short hair hides no seam, so the
    // thighs and shoulders run into the body more softly.
    let stout = |p: [f32; 3]| thick * (0.80 + 0.20 * smooth(0.22, 0.50, p[1]));
    let near = |p: [f32; 3]| 1.0 + 0.15 * smooth(0.36, 0.44, p[1]);
    // The widest dogs are heavy in front and lighter behind.
    let light = 1.0 - 0.34 * (g("body.wide") - 0.5).max(0.0);
    // A greyhound's belly runs up steeply behind the ribs.
    let from = 0.02 + 0.14 * tuck.max(0.0);
    let tucked = |p: [f32; 3]| {
        let waist = smooth(from, -0.18, p[2]) * smooth(-0.46, -0.32, p[2]);
        let up = 0.105 * tuck.max(0.0) * waist * smooth(0.68, 0.64, p[1]);
        // And the ribs reach down to the elbows.
        let keel = 0.05 * (deep - 1.0).max(0.0);
        let down = keel * smooth(-0.12, 0.05, p[2]) * smooth(0.40, 0.25, p[2]);
        [p[0], p[1] + up - down * smooth(0.68, 0.64, p[1]), p[2]]
    };
    let mut rows: Vec<Row> = Vec::new();
    for &(on, a, b, ra, rb, w, soft) in FLESH {
        rows.push(match on {
            Fore(_) => (
                on,
                limb(a, front),
                limb(b, front),
                ra * stout(a),
                rb * stout(b),
                w,
                near(b) * soft,
            ),
            Hind(_) => (
                on,
                limb(if a[2] > -0.2 { tucked(a) } else { a }, back),
                limb(b, back),
                ra * stout(a) * light,
                rb * stout(b) * light,
                w,
                near(b) * soft,
            ),
            Mid(TAIL) => continue,
            Mid(NECK) => (
                on,
                on_neck(a),
                on_neck(b),
                ra * base,
                rb * neck.powf(0.75),
                w * 1.02,
                soft,
            ),
            // The throat is laid with the head.
            Mid(NAPE) if b[2] < a[2] => continue,
            Mid(NAPE) => (
                on,
                on_neck(a),
                on_neck(b),
                ra * neck.powf(0.75),
                rb * neck * 1.02,
                w * 1.0,
                0.03,
            ),
            // The breast.
            Mid(_) => {
                let back = |p: [f32; 3]| put([p[0], p[1] + 0.025 * sight, p[2] - 0.010 * sight]);
                let k = 1.0 - 0.42 * sight;
                (on, back(a), back(b), ra * k, rb * k, w * wide, soft)
            }
            Side(_) => (on, put(a), put(b), ra, rb, w, soft),
        });
    }

    // The trunk; the belly of a stout dog hangs, the ribs of a deep one reach
    // down to the elbows.
    let station = |i: usize| {
        let (on, [a, b]) = TRUNK[i];
        let [y, z, r, w] = [0, 1, 2, 3].map(|k| a[k] + (b[k] - a[k]) * sight);
        let more = (deep - 1.0) * (1.0 - sight) * smooth(-0.25, 0.05, z);
        let waist = -0.16 * tuck.min(0.0) * smooth(from, -0.20, z);
        let k = (1.0 + more) * (1.0 + waist);
        let y = y - r * more;
        (on, put([0.0, y, z]), r * k, w * wide / (1.0 + waist).sqrt())
    };
    for i in 1..TRUNK.len() {
        let ((on, a, ra, wa), (_, b, rb, wb)) = (station(i - 1), station(i));
        rows.push((Mid(on), a, b, ra, rb, 0.5 * (wa + wb), 0.02));
    }

    // The tail: straight, or up and over the back.
    let root = put([0.0, 0.708, -0.385]);
    let far = 0.62 * span(g("tail.long"), 0.25, 1.0, 1.35);
    let fat = 0.032 * span(g("tail.thick"), 0.55, 1.0, 1.75);
    let curl = g("tail.curl").max(0.0);
    let mut way = 0.80 - 1.1 * g("tail.high");
    let mut at = Vec3::from_array(root);
    let steps = 9;
    let mut line = vec![at];
    for i in 0..steps {
        let step = vec3(0.0, -way.sin(), -way.cos()) * far / steps as f32;
        at += step + Vec3::X * 0.02 * curl * i as f32 / steps as f32;
        line.push(at);
        way -= (0.05 + 0.62 * curl) * (1.0 - 0.3 * i as f32 / steps as f32);
    }
    let round = |i: usize| {
        let t = i as f32 / steps as f32;
        fat * (1.12 - 0.42 * t) * (1.0 - 0.72 * t.powi(3))
    };
    for i in 0..steps {
        let (a, b) = (line[i].to_array(), line[i + 1].to_array());
        rows.push((
            Mid(TAIL),
            a,
            b,
            round(i),
            round(i + 1),
            1.0,
            if i == 0 { 0.05 } else { 0.001 },
        ));
    }
    s.tail = [
        root,
        if curl > 0.3 {
            line[3].to_array()
        } else {
            line[steps].to_array()
        },
    ];
    s.flesh = &[];

    // How large it is drawn: at the height the wolf's body has now.
    let height = 0.393 * 2.19f32.powf(g("size.height"));
    s.size = height / (WITHERS - drop);
    // Small dogs have large heads.
    let real = 0.00108 * (height / 0.57).powf(0.72) * span(g("head.big"), 0.78, 1.0, 1.25);
    let big = real / s.size;
    head(d, &mut s, &mut rows, big, poll);
    // Eyes grow less than heads do.
    s.eye_radius *= (0.57 / height).powf(0.12);
    if let Some(look) = &mut s.dog {
        look.elbow = ELBOW * leg;
    }

    for (paw, k) in s.paws.iter_mut().zip([thick, thick]) {
        paw.wide *= k * 0.94;
        paw.toe *= k * 1.05;
        paw.claw *= 0.8;
    }
    s.head = rows;
    s.mass = 32.0 * (height / 0.57).powi(3) * (wide / 1.2) / s.size.powi(3);
    s.lean = 0.14 - 0.10 * g("coat.long").max(0.0);
    // It carries its head well above the back.
    s.easy = [-0.10, -0.05, 0.16];
    s.flag = 0.5;
    s
}

/// The skull with its flesh, in millimetres of a dog 57 cm high.
fn head(d: &Dials, s: &mut Sheet, rows: &mut Vec<Row>, big: f32, poll: [f32; 3]) {
    let g = |name: &str| d.get(name);
    // From the front teeth to the iris, and what else the dials say.
    let l = span(g("muzzle.long"), 26.0, 112.0, 158.0);
    let w = span(g("muzzle.wide"), 0.62, 1.0, 1.45);
    let h = span(g("muzzle.deep"), 0.72, 1.0, 1.25);
    let c = span(g("head.wide"), 0.74, 1.0, 1.30);
    let stop = g("head.stop");
    let hang = 1.0 + g("lip.hang");
    let dome = g("head.dome");
    let crown = 6.0 * stop;
    let brow = 5.0 * (stop + 0.5).min(0.0);
    let lean = 0.10f32;
    let mut skull = Skull {
        rows: &[],
        big,
        tip: [8.0, 31.0],
        nose: [0.0, 0.0],
        lean,
    };
    // It hangs on the neck by the back of the head.
    let hung = skull.at([0.0, -l - 86.0, 62.0]);
    skull.nose = [poll[1] - hung[1], poll[2] - hung[2]];
    s.spine[5] = [0.0, skull.nose[0], skull.nose[1]];

    // The nose does not grow as wide as the jaws.
    let short = smooth(75.0, 55.0, l);
    let pad = if w > 1.0 { w.powf(0.4) } else { w } * (1.0 + 0.16 * short);
    let z = |t: f32| -l * t;
    let b = |back: f32| -l - back;
    // Muzzles longer than wide are finer in front.
    let fine = 1.0 - 0.10 * g("muzzle.long").max(0.0);
    let (v, f) = (w * h, fine);
    #[rustfmt::skip]
    let bone: Vec<Row> = vec![
        // The brain case under its muscles, and the bump behind.
        (Mid(HEAD), [0.0, b(84.0), 56.0 + 5.0 * dome], [0.0, b(28.0), 57.0 + crown + 10.0 * dome], 28.0, 27.0, 2.55 * c, 28.0),
        (Mid(HEAD), [0.0, b(98.0), 68.0], [0.0, b(60.0), 68.0], 17.0, 18.0, 2.2, 24.0),
        // The forehead with its furrow, over the stop, and the brows.
        (Mid(HEAD), [0.0, b(44.0), 68.0 + crown + 14.0 * dome], [0.0, b(10.0 + 8.0 * dome), 67.0 + crown + 13.0 * dome], 24.0, 20.0, 2.2 * c, 16.0),
        (Side(HEAD), [25.0 * c, b(1.0 + 7.0 * dome), 78.0 + brow - 2.0 * dome], [47.0 * c, b(22.0), 68.5 + 0.5 * brow + 5.0 * dome], 10.0, 13.0, 1.0, 20.0),
        // The bridge, flat on top.
        (Mid(HEAD), [0.0, b(-10.0 - 2.0 * dome), 37.0 + 10.0 * dome], [0.0, -20.0, 27.5], 16.0, 15.0 * f, 1.62 * w, 14.0),
        // The upper jaw, square in front.
        (Mid(HEAD), [0.0, b(-10.0), 20.0], [0.0, -24.0, 13.0], 31.0 * h, 24.5 * h * f, 1.30 * w, 14.0),
        // Full lips, and the flews that hang from them.
        (Side(HEAD), [18.0 * w, -13.0, 8.0], [28.0 * w, z(0.52), 2.0], 17.0 * v, 20.0 * v, 1.0, 12.0),
        (Side(HEAD), [28.0 * w, z(0.52), 2.0], [38.0 * w, z(0.98), 4.0], 20.0 * v, 22.0 * v, 1.0, 12.0),
        (Side(HEAD), [24.0 * w, z(0.21), -3.0 - 5.5 * hang], [33.0 * w, z(0.68), -7.0 - 9.0 * hang], 13.0, 15.5, 1.0, 10.0),
        // The lower jaw.
        (Mid(HEAD), [0.0, -34.0, -16.5], [0.0, z(0.85), -25.0], 9.0, 17.0, 0.95 * w, 5.0),
        (Mid(HEAD), [0.0, -32.0, -14.5], [0.0, z(0.55), -18.0], 8.5, 11.0, 2.0 * w, 8.0),
        (Side(HEAD), [17.0 * w, z(0.75), -22.0], [37.0 * c, b(38.0), -9.0 + 5.0 * dome], 14.0, 22.0, 1.0, 22.0),
        // Cheekbones, and the muscle that shuts the jaw.
        (Side(HEAD), [42.0 * c, b(-2.0), 28.0], [52.0 * c, b(40.0), 38.0], 12.0, 18.0, 1.0, 26.0),
        (Side(HEAD), [41.0 * c, b(62.0), 22.0], [38.0 * c, b(24.0), 2.0 + 7.0 * dome], 29.0, 26.0 - 2.0 * dome, 0.95, 24.0),
        // Skin under the jaw.
        (Mid(HEAD), [0.0, b(0.0), -17.0 + 7.0 * dome], [0.0, b(64.0), -26.0 + 6.0 * dome], 19.0, 31.0, 1.20, 26.0),
        // The nose.
        (Mid(HEAD), [0.0, -16.0, 31.0 + 2.5 * short], [0.0, -3.5, 29.5 + 1.5 * short], 10.5 + 2.5 * short, 9.5 + 2.5 * short, 2.20 * pad, 9.0),
        (Mid(HEAD), [0.0, -12.0, 19.0], [0.0, -5.0, 18.5], 9.5, 8.2, 1.95 * pad, 6.0),
    ];
    rows.extend(skull.place(&bone));
    // On a short face there is more skin than skull: a roll over the nose,
    // furrows between the brows, folds down the cheeks, and lips that hang
    // over a jaw that stands out in front.
    if l < 60.0 {
        let folds: [Row; 9] = [
            (
                Side(HEAD),
                [0.0, b(-10.0), 47.0],
                [25.0 * c, b(-7.0), 38.0],
                13.0,
                12.0,
                1.0,
                5.0,
            ),
            (
                Side(HEAD),
                [25.0 * c, b(-7.0), 38.0],
                [45.0 * c, b(-2.0), 8.0],
                12.0,
                13.0,
                1.0,
                6.0,
            ),
            (
                Side(HEAD),
                [45.0 * c, b(-2.0), 8.0],
                [43.0 * c, b(2.0), -22.0],
                13.0,
                14.0,
                1.0,
                8.0,
            ),
            (
                Side(HEAD),
                [8.0, b(12.0), 74.0],
                [11.0, b(30.0), 98.0],
                7.0,
                6.0,
                1.0,
                12.0,
            ),
            (
                Side(HEAD),
                [23.0 * c, b(3.0), 80.0],
                [47.0 * c, b(14.0), 78.0],
                9.0,
                9.0,
                1.0,
                7.0,
            ),
            // The broad flat top between the ears.
            (
                Side(HEAD),
                [30.0 * c, b(38.0), 74.0],
                [31.0 * c, b(74.0), 72.0],
                21.0,
                20.0,
                1.0,
                16.0,
            ),
            (
                Side(HEAD),
                [21.0, -3.0, 0.0],
                [40.0 * c, b(-4.0), -34.0],
                16.0,
                18.0,
                1.0,
                9.0,
            ),
            (
                Mid(HEAD),
                [0.0, 0.0, -30.0],
                [0.0, -30.0, -34.0],
                15.0,
                20.0,
                1.7,
                8.0,
            ),
            (
                Side(HEAD),
                [30.0 * c, b(26.0), -28.0],
                [38.0 * c, b(76.0), -16.0],
                20.0,
                24.0,
                1.0,
                12.0,
            ),
        ];
        rows.extend(skull.place(&folds));
    }
    // From under the jaw down to the breast.
    let under = skull.at([0.0, b(66.0), -20.0]);
    let throat = skull.at([0.0, b(120.0), -72.0]);
    let lean = span(d.get("neck.thick"), 0.62, 1.0, 1.10);
    rows.push((
        Mid(NAPE),
        under,
        throat,
        33.0 * big * lean.sqrt(),
        52.0 * big * lean,
        1.2,
        0.05,
    ));

    let eye = [39.0 * c.sqrt(), b(-3.0), 62.0];
    s.mouth = skull.at([0.0, -10.0, -14.0]);
    s.nostril = (skull.at([12.5 * pad, 4.0, 28.0]), 5.4 * big);
    s.lips = (
        [
            skull.at([0.0, -20.0, -5.0]),
            skull.at([0.0, z(0.84), -34.0 - 5.0 * hang]),
        ],
        1.7 * big,
    );
    s.eye = skull.at(eye);
    s.eye_radius = 10.6 * big * (1.0 - 0.11 * short);
    s.gaze = [0.46, 0.03, 0.88];
    s.whiskers = (skull.at([0.0, -38.0, 13.0]), 62.0 * big);

    // The ear. A hanging one leaves the head outward and folds near its root.
    let falls = smooth(-0.9, 0.5, g("ear.hang"));
    let tall = big * span(g("ear.long"), 62.0, 128.0, 215.0);
    let root = Vec3::from_array(skull.at([(38.0 + 9.0 * falls) * c, b(72.0), 80.0 - 13.0 * falls]));
    let up = vec3(0.40, 0.92, -0.05)
        .lerp(vec3(0.99, -0.04, -0.03), falls)
        .normalize();
    // One that only tips over falls outward and back, not onto the cheek.
    let down = vec3(0.80, -0.42, -0.42)
        .lerp(
            vec3(0.27, -0.95, 0.14 - 0.20 * g("head.dome")),
            smooth(0.5, 0.95, falls),
        )
        .normalize();
    let fold = Fold {
        up,
        down,
        open: vec3(0.10, -0.76, -0.62),
        at: 0.85 - 0.75 * falls,
        soft: 0.10 + 0.05 * falls,
        long: tall,
        half: 0.40 * span(g("ear.wide"), 0.65, 1.0, 1.35),
    };
    let fold = (falls > 0.02).then_some(fold);
    let tip = match fold {
        Some(f) => root + f.up * tall * f.at + f.down * tall * (1.0 - f.at),
        None => root + up * tall,
    };
    s.ear = [root.to_array(), tip.to_array()];
    s.ear_cup = [0.27 * span(g("ear.wide"), 0.75, 1.0, 1.35), 2.35];

    let [back, pale, ears] = match d.picked("coat.colour") {
        Some("black") => [[0.016, 0.015, 0.015]; 3],
        Some("chocolate") => [
            [0.060, 0.026, 0.013],
            [0.075, 0.034, 0.018],
            [0.050, 0.021, 0.011],
        ],
        Some("tan") => [
            [0.29, 0.150, 0.068],
            [0.50, 0.330, 0.175],
            [0.022, 0.017, 0.014],
        ],
        Some("fawn") => [
            [0.36, 0.215, 0.110],
            [0.50, 0.350, 0.210],
            [0.36, 0.220, 0.118],
        ],
        Some("rust") => [
            [0.215, 0.092, 0.038],
            [0.29, 0.140, 0.062],
            [0.012, 0.011, 0.011],
        ],
        // White under a dark blanket, ears dark outside.
        Some("white") => [
            [0.60, 0.560, 0.510],
            [0.80, 0.780, 0.740],
            [0.034, 0.030, 0.028],
        ],
        // Yellow, deeper on the ears and along the back.
        _ => [
            [0.62, 0.470, 0.290],
            [0.76, 0.640, 0.460],
            [0.54, 0.355, 0.185],
        ],
    }
    .map(Vec3::from_array);
    s.dog = Some(Look {
        skull,
        eye: Vec3::from_array([eye[0], eye[2], eye[1]]),
        nose: [23.0 * pad, 42.0, 9.0],
        corner: [z(0.84), -34.0 - 5.0 * hang],
        flews: 0.52,
        fold,
        folds: (l < 60.0).then_some(c),
        elbow: ELBOW,
        long: span(g("coat.long"), 0.006, 0.030, 0.090),
        back,
        pale,
        ears,
        dark: match d.picked("coat.pattern") {
            Some("saddle") => Some((Dark::Saddle, vec3(0.0125, 0.0108, 0.0100))),
            Some("mask") => Some((Dark::Mask, vec3(0.030, 0.027, 0.026))),
            Some("pied") => Some((Dark::Pied, vec3(0.40, 0.205, 0.092))),
            Some("points") => Some((Dark::Points, vec3(0.0125, 0.0115, 0.0115))),
            _ => None,
        },
        bare: vec3(0.014, 0.012, 0.012),
        iris: match d.picked("eye.colour") {
            Some("blue") => AnimalEye::DogBlue,
            Some("brown") => AnimalEye::DogBrown,
            Some("warm") => AnimalEye::DogWarm,
            Some("heavy") => AnimalEye::DogHeavy,
            _ => AnimalEye::Dog,
        },
    });
}
