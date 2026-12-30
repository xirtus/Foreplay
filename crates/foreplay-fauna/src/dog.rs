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
use crate::ridge::Belly;
use crate::wild_coat::Wild;
use On::{Fore, Hind, Mid, Side};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

pub const LABRADOR: Breed = Breed {
    name: "Labrador retriever",
    dials: &[
        ("size.height", 0.47),
        ("body.wide", 0.4),
        ("body.tuck", -0.6),
        ("leg.thick", 0.85),
        ("ear.hang", 0.8),
        ("tail.thick", 0.5),
        ("coat.long", -0.55),
        ("body.deep", 0.7),
        ("neck.thick", 0.55),
        ("leg.long", -0.13),
        ("tail.long", -0.25),
        ("head.big", 0.2),
        ("muzzle.deep", 0.45),
        ("muzzle.wide", 0.1),
    ],
    picks: &[("coat.colour", "yellow")],
};

pub const GERMAN_SHEPHERD: Breed = Breed {
    name: "German shepherd",
    dials: &[
        ("size.height", 0.63),
        ("body.long", 0.3),
        ("body.tuck", 0.1),
        ("body.deep", 0.4),
        ("leg.long", -0.06),
        ("neck.thick", 0.7),
        ("head.wide", -0.12),
        ("head.stop", -0.4),
        ("muzzle.long", 0.1),
        ("muzzle.wide", -0.15),
        ("lip.hang", -0.7),
        ("ear.hang", -1.0),
        ("ear.long", 0.0),
        ("ear.wide", -0.75),
        ("tail.long", -0.05),
        ("tail.thick", 0.1),
        ("tail.high", -0.5),
        ("coat.long", 0.2),
        ("body.wide", -0.25),
        ("leg.thick", 0.4),
        ("muzzle.deep", 0.45),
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
        ("neck.thick", 0.9),
        ("head.wide", 0.0),
        ("head.stop", -0.1),
        ("muzzle.long", -0.1),
        ("muzzle.wide", -0.5),
        ("lip.hang", -0.85),
        ("ear.hang", -1.0),
        ("ear.long", -0.5),
        ("ear.wide", -0.35),
        ("tail.long", 0.05),
        ("tail.thick", 0.1),
        ("tail.high", 0.7),
        ("tail.curl", 0.5),
        ("coat.long", 0.45),
        ("leg.thick", 0.5),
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
        ("body.long", 0.42),
        ("body.deep", 0.6),
        ("body.wide", 0.4),
        ("body.tuck", 0.0),
        ("leg.long", -0.88),
        ("leg.thick", 0.35),
        ("neck.long", 0.2),
        ("head.big", 0.25),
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
        ("body.tuck", 0.65),
        ("leg.long", 0.3),
        ("leg.thick", -0.35),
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
    picks: &[("coat.colour", "fawn"), ("coat.pattern", "brindle"), ("eye.colour", "warm")],
};

/// Low, broad and wrinkled, with a jaw that stands out under a short nose.
pub const BULLDOG: Breed = Breed {
    name: "English bulldog",
    dials: &[
        ("size.height", -0.10),
        ("body.long", -0.9),
        ("body.deep", 0.9),
        ("body.wide", 1.0),
        ("body.tuck", 0.0),
        ("leg.long", -0.6),
        ("leg.thick", 0.7),
        ("neck.long", -1.0),
        ("neck.thick", 0.9),
        ("head.big", 1.0),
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
    /// Thin broken stripes that run down the sides.
    Brindle,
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
    pub shape: Option<Shape>,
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
    if !d.is_finite() {
        return at;
    }
    let end = if d < 0.0 { low } else { high };
    at * (end / at).powf(d.abs())
}

impl Plan {
    /// A dog of these dials.
    pub fn dog(dials: &Dials, seed: u64) -> Self {
        let mut dog = Self::pawed(seed, sheet(dials));
        // Whatever the dials make of it, it weighs what its body does.
        dog.mass = dog.weighed(60).kg;
        // Long hair stands on wool.
        dog.skin.lean = dials.get("coat.long") > 0.0;
        dog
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

/// The height of a wolf's withers on its sheet.
const WITHERS: f32 = 0.775;
/// Under this height it is all leg.
const ELBOW: f32 = 0.47;

/// About where the shoulder and the hip are, which stay over the paws.
const FRONT: f32 = 0.200;
const BACK: f32 = -0.380;

/// How a breed's body is stretched from the wolf's.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    leg: f32,
    long: f32,
    wide: f32,
    /// How long the neck is, and where it begins on the wolf.
    reach: f32,
    nape: [f32; 3],
    /// How plainly the muscles show.
    shown: f32,
}

impl Shape {
    fn put(&self, p: [f32; 3]) -> [f32; 3] {
        let y = if p[1] < ELBOW {
            p[1] * self.leg
        } else {
            p[1] - ELBOW * (1.0 - self.leg)
        };
        [p[0], y, p[2] * self.long]
    }

    /// Paws keep their length however short the leg is.
    fn limb(&self, p: [f32; 3], over: f32) -> [f32; 3] {
        let q = self.put(p);
        let low = smooth(0.12, 0.02, p[1]);
        let out = p[0] * (1.0 + 0.5 * (self.wide - 1.0));
        // A short foreleg stands as upright as a long one.
        let ahead = if over > 0.0 { 0.055 * (1.0 - self.leg) * smooth(0.42, 0.06, p[1]) } else { 0.0 };
        [out, q[1] + (p[1] - q[1]) * low, over * self.long + (p[2] - over) - ahead]
    }

    /// It carries its neck a little higher than a wolf.
    fn on_neck(&self, p: [f32; 3]) -> [f32; 3] {
        let (q, nape) = (self.put(p), self.put(self.nape));
        let (y, z) = (q[1] - nape[1], q[2] - nape[2]);
        let (s, c) = 0.06f32.sin_cos();
        [q[0], nape[1] + (c * y + s * z) * self.reach, nape[2] + (c * z - s * y) * self.reach]
    }

    /// The bellies of its muscles from the side, on the sheet it is drawn on.
    pub(crate) fn bellies(&self) -> Vec<Belly> {
        let on = |&[x, y, half]: &[f32; 3]| {
            let up = (955.0 - y) * 0.000_861;
            let ahead = if x < 385.0 { 0.155 + (385.0 - x) * 0.000_96 } else { 0.155 - (x - 385.0) * 0.000_82 };
            // The leg behind is stretched back there; ours stands.
            let back = if x > 860.0 { 0.075 * ((0.61 - up) / 0.40).clamp(0.0, 1.0) } else { 0.0 };
            let p = [0.0, up, ahead + back];
            let q = if ahead > 0.30 && up > 0.60 {
                self.on_neck(p)
            } else if up < ELBOW && x < 400.0 {
                self.limb(p, FRONT)
            } else if x > 860.0 {
                self.limb(p, BACK)
            } else {
                self.put(p)
            };
            [q[1], q[2], half * 0.001_25]
        };
        MUSCLES.iter().map(|&(line, high)| (line.iter().map(on).collect(), high * self.shown)).collect()
    }
}

/// The muscles of a dog, read off an anatomy plate that shows them from the
/// left (Ellenberger, Baum and Dittrich, the dog, plate 2): places on it, about
/// 0.9 mm each, and half the breadth there; how far each stands out, in
/// millimetres, is a guess after Andreas's muscle sheets.
#[rustfmt::skip]
const MUSCLES: &[(&[[f32; 3]], f32)] = &[
    // The straps of the neck, and the hood before the shoulder blade.
    (&[[170.0, 30.0, 22.0], [195.0, 120.0, 22.0], [215.0, 230.0, 15.0], [235.0, 330.0, 10.0]], 5.0),
    (&[[140.0, 40.0, 12.0], [165.0, 140.0, 12.0], [185.0, 250.0, 8.0]], 4.0),
    (&[[270.0, 90.0, 25.0], [270.0, 150.0, 22.0], [262.0, 230.0, 10.0]], 3.5),
    // Before the spine of the blade, and behind it.
    (&[[310.0, 130.0, 12.0], [275.0, 210.0, 14.0], [255.0, 280.0, 8.0]], 5.0),
    (&[[370.0, 110.0, 18.0], [330.0, 180.0, 20.0], [290.0, 260.0, 15.0]], 5.0),
    (&[[235.0, 300.0, 10.0], [245.0, 370.0, 12.0], [262.0, 430.0, 6.0]], 5.0),
    // Both heads of the triceps, down to the point of the elbow.
    (&[[345.0, 260.0, 16.0], [355.0, 330.0, 22.0], [368.0, 410.0, 16.0], [378.0, 470.0, 8.0]], 7.0),
    (&[[285.0, 350.0, 14.0], [300.0, 400.0, 28.0], [335.0, 450.0, 16.0], [370.0, 485.0, 6.0]], 9.0),
    // The forearm.
    (&[[335.0, 520.0, 16.0], [332.0, 600.0, 15.0], [340.0, 740.0, 6.0]], 4.0),
    (&[[370.0, 520.0, 9.0], [375.0, 620.0, 10.0], [378.0, 760.0, 5.0]], 4.0),
    // The broad muscle of the back, the ribs under the points of the saw
    // muscle, the belly's wall and the breast.
    (&[[400.0, 350.0, 20.0], [450.0, 250.0, 45.0], [540.0, 190.0, 50.0], [640.0, 180.0, 35.0], [700.0, 215.0, 12.0]], 4.5),
    (&[[470.0, 400.0, 7.0], [500.0, 330.0, 7.0]], 3.0),
    (&[[520.0, 380.0, 7.0], [548.0, 300.0, 7.0]], 3.0),
    (&[[575.0, 350.0, 7.0], [600.0, 280.0, 7.0]], 3.0),
    (&[[630.0, 315.0, 7.0], [652.0, 250.0, 7.0]], 3.0),
    (&[[440.0, 390.0, 20.0], [560.0, 365.0, 28.0], [680.0, 310.0, 36.0], [790.0, 260.0, 26.0]], 3.0),
    (&[[400.0, 440.0, 18.0], [480.0, 450.0, 16.0], [580.0, 420.0, 10.0]], 3.0),
    (&[[640.0, 130.0, 20.0], [760.0, 120.0, 20.0], [860.0, 115.0, 12.0]], 3.0),
    // The rump, the strap down the front of the thigh, the great extensor.
    (&[[890.0, 120.0, 18.0], [930.0, 145.0, 32.0], [975.0, 190.0, 15.0]], 6.0),
    (&[[1010.0, 150.0, 10.0], [1030.0, 180.0, 14.0]], 4.0),
    (&[[868.0, 150.0, 8.0], [880.0, 250.0, 10.0], [895.0, 340.0, 12.0], [925.0, 430.0, 10.0]], 5.0),
    (&[[930.0, 230.0, 28.0], [940.0, 320.0, 32.0], [960.0, 410.0, 22.0]], 6.0),
    // The biceps of the thigh, and the muscle behind it.
    (&[[1025.0, 215.0, 16.0], [1040.0, 300.0, 30.0], [1050.0, 400.0, 32.0], [1070.0, 500.0, 18.0], [1085.0, 570.0, 8.0]], 8.0),
    (&[[1080.0, 230.0, 10.0], [1085.0, 300.0, 12.0], [1080.0, 400.0, 10.0]], 5.0),
    // Calf and shin, and the tendon to the heel.
    (&[[1085.0, 510.0, 14.0], [1115.0, 590.0, 14.0], [1170.0, 680.0, 6.0]], 6.0),
    (&[[1010.0, 520.0, 14.0], [1060.0, 610.0, 14.0], [1120.0, 700.0, 7.0]], 5.0),
];

fn sheet(d: &Dials) -> Sheet {
    let g = |name: &str| d.get(name);
    let mut s = crate::wolf::lean(false);
    s.name = "dog";
    s.coat = Wild::Dog;

    // The trunk and the legs.
    let leg = span(g("leg.long"), 0.26, 0.90, 1.12);
    let thick = span(g("leg.thick"), 0.72, 1.12, 1.50);
    let long = span(g("body.long"), 0.86, 0.96, 1.18);
    let deep = span(g("body.deep"), 0.85, 1.0, 1.18);
    let wide = span(g("body.wide"), 0.80, 1.08, 1.45);
    let tuck = g("body.tuck");
    let neck = span(g("neck.thick"), 0.86, 1.26, 1.70);
    // A slender neck still grows out of the breast.
    let base = neck.powf(0.35);
    let reach = span(g("neck.long"), 0.65, 1.02, 1.30);
    let drop = ELBOW * (1.0 - leg);
    let shape = Shape {
        leg,
        long,
        wide,
        reach,
        nape: s.spine[2],
        shown: (0.62 + 0.35 * tuck).clamp(0.40, 0.90),
    };
    let put = |p: [f32; 3]| shape.put(p);
    let limb = |p: [f32; 3], over: f32| shape.limb(p, over);
    s.fore = s.fore.map(|p| limb(p, FRONT));
    s.hind = s.hind.map(|p| limb(p, BACK));
    let on_neck = |p: [f32; 3]| shape.on_neck(p);
    let poll = on_neck(s.spine[4]);
    for i in 0..5 {
        s.spine[i] = if i < 3 {
            put(s.spine[i])
        } else {
            on_neck(s.spine[i])
        };
    }
    s.rump = put(s.rump);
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
        let keel = 0.20 * (deep - 1.0).max(0.0);
        let down = keel * smooth(-0.12, 0.05, p[2]) * smooth(0.40, 0.25, p[2]);
        [p[0], p[1] + up - down * smooth(0.68, 0.64, p[1]), p[2]]
    };
    let mut rows: Vec<Row> = Vec::new();
    for &(on, a, b, ra, rb, w, soft) in s.flesh {
        rows.push(match on {
            Fore(_) => (
                on,
                limb(a, FRONT),
                limb(b, FRONT),
                ra * stout(a),
                rb * stout(b),
                w,
                near(b) * soft,
            ),
            Hind(_) => (
                on,
                limb(if a[2] > -0.2 { tucked(a) } else { a }, BACK),
                limb(b, BACK),
                ra * stout(a) * light,
                rb * stout(b) * light,
                w,
                near(b) * soft,
            ),
            Mid(TAIL) => continue,
            // The windpipe is laid with the head.
            Mid(NECK) if b[2] < a[2] => continue,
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
            // The ruff stays with the wolf.
            Mid(CHEST) if b[1] > 0.68 && b[2] > 0.3 => {
                let b = [b[0], b[1], b[2] - 0.035];
                (on, put(a), put(b), ra * 0.86, rb * base, w * wide, soft)
            }
            // The withers run out into the back without a step.
            Mid(CHEST) if a[1] > 0.70 => (on, put([0.0, 0.690, -0.020]), put(b), 0.030, rb, w * wide, soft),
            // The skin between the thighs and the belly goes up with the waist.
            Mid(PELVIS) if b[1] < 0.52 => {
                let up = |p: [f32; 3]| [p[0], p[1] + 0.130 * tuck.max(0.0), p[2]];
                let thin = 1.0 - 0.35 * tuck.max(0.0);
                (
                    on,
                    put(up(a)),
                    put(up(b)),
                    ra * thin,
                    rb * thin,
                    w * wide,
                    soft,
                )
            }
            Mid(_) => {
                // The waist goes up, the breast down.
                let waist =
                    |z: f32| 1.0 - (0.16 + 0.34 * tuck.max(0.0)) * tuck * smooth(from, -0.20, z);
                let k = |z: f32| waist(z) * (1.0 + (deep - 1.0) * smooth(-0.25, 0.05, z));
                (
                    on,
                    put(tucked(a)),
                    put(tucked(b)),
                    ra * k(a[2]),
                    rb * k(b[2]),
                    w * wide / k(b[2]).sqrt(),
                    soft.max(0.035),
                )
            }
            Side(_) => (on, put(a), put(b), ra, rb, w, soft),
        });
    }

    // Short hair shows the back as it is: level from the withers to the rump.
    rows.push((
        Mid(LOIN),
        put([0.0, 0.692, 0.120]),
        put([0.0, 0.692, -0.300]),
        0.032,
        0.032,
        1.30 * wide,
        0.05,
    ));

    // The tail: straight, or up and over the back.
    let root = put([0.0, 0.690, -0.430]);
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
            if i == 0 { 0.05 } else { 0.004 },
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
    let real = 0.00108 * (height / 0.57).powf(0.72) * span(g("head.big"), 0.78, 1.0, 1.45);
    let big = real / s.size;
    let breast = (on_neck([0.0, 0.660, 0.370]), 0.049 * neck.powf(0.75));
    head(d, &mut s, &mut rows, big, poll, breast);
    // Eyes grow less than heads do.
    s.eye_radius *= (0.57 / height).powf(0.12);
    if let Some(look) = &mut s.dog {
        look.elbow = ELBOW * leg;
        look.shape = Some(shape);
    }

    for (paw, k) in s.paws.iter_mut().zip([thick, thick]) {
        paw.wide *= k * 0.80;
        paw.toe *= k * 0.92;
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
fn head(d: &Dials, s: &mut Sheet, rows: &mut Vec<Row>, big: f32, poll: [f32; 3], breast: ([f32; 3], f32)) {
    let g = |name: &str| d.get(name);
    // From the front teeth to the iris, and what else the dials say.
    let l = span(g("muzzle.long"), 26.0, 112.0, 158.0);
    let w = span(g("muzzle.wide"), 0.62, 1.0, 1.45);
    let h = span(g("muzzle.deep"), 0.72, 1.0, 1.25);
    let c = span(g("head.wide"), 0.74, 1.0, 1.30);
    let stop = g("head.stop");
    let hang = 1.0 + g("lip.hang");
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
        (Mid(HEAD), [0.0, b(84.0), 56.0], [0.0, b(28.0), 57.0 + crown], 28.0, 27.0, 2.55 * c, 28.0),
        (Mid(HEAD), [0.0, b(98.0), 68.0], [0.0, b(60.0), 68.0], 17.0, 18.0, 2.2, 24.0),
        // The forehead with its furrow, over the stop, and the brows.
        (Mid(HEAD), [0.0, b(44.0), 68.0 + crown], [0.0, b(8.0), 67.0 + crown], 24.0, 20.0, 2.2 * c, 16.0),
        (Side(HEAD), [25.0 * c, b(1.0), 78.0 + brow], [47.0 * c, b(22.0), 68.5 + 0.5 * brow], 10.0, 13.0, 1.0, 20.0),
        // The bridge, flat on top.
        (Mid(HEAD), [0.0, b(-10.0), 37.0], [0.0, -20.0, 27.5], 16.0, 15.0 * f, 1.62 * w, 14.0),
        // The upper jaw, square in front.
        (Mid(HEAD), [0.0, b(-10.0), 20.0], [0.0, -24.0, 13.0], 31.0 * h, 24.5 * h * f, 1.30 * w, 14.0),
        // Full lips, and the flews that hang from them.
        (Side(HEAD), [18.0 * w, -13.0, 8.0], [28.0 * w, z(0.52), 2.0], 17.0 * v, 20.0 * v, 1.0, 12.0),
        (Side(HEAD), [28.0 * w, z(0.52), 2.0], [38.0 * w, z(0.98), 4.0], 20.0 * v, 22.0 * v, 1.0, 12.0),
        (Side(HEAD), [24.0 * w, z(0.21), -3.0 - 5.5 * hang], [33.0 * w, z(0.68), -7.0 - 9.0 * hang], 13.0, 15.5, 1.0, 10.0),
        // The lower jaw.
        (Mid(HEAD), [0.0, -34.0, -16.5], [0.0, z(0.85), -25.0], 9.0, 17.0, 0.95 * w, 5.0),
        (Mid(HEAD), [0.0, -32.0, -14.5], [0.0, z(0.55), -18.0], 8.5, 11.0, 2.0 * w, 8.0),
        (Side(HEAD), [17.0 * w, z(0.75), -22.0], [37.0 * c, b(38.0), -9.0], 14.0, 22.0, 1.0, 22.0),
        // Cheekbones, and the muscle that shuts the jaw.
        (Side(HEAD), [42.0 * c, b(-2.0), 28.0], [52.0 * c, b(40.0), 38.0], 12.0, 18.0, 1.0, 26.0),
        (Side(HEAD), [41.0 * c, b(62.0), 22.0], [38.0 * c, b(24.0), 2.0], 29.0, 26.0, 0.95, 24.0),
        // Skin under the jaw.
        (Mid(HEAD), [0.0, b(0.0), -17.0], [0.0, b(64.0), -26.0], 19.0, 31.0, 1.20, 26.0),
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
    let throat = skull.at([0.0, b(122.0), -52.0]);
    let lean = span(d.get("neck.thick"), 0.62, 1.0, 1.10);
    rows.push((
        Mid(NAPE),
        under,
        throat,
        33.0 * big * lean.sqrt(),
        42.0 * big * lean,
        1.2,
        0.05,
    ));
    rows.push((Mid(NECK), throat, breast.0, 42.0 * big * lean, breast.1, 1.0, 0.05));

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
        .lerp(vec3(0.27, -0.95, 0.14), smooth(0.5, 0.95, falls))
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
            Some("brindle") => Some((Dark::Brindle, vec3(0.085, 0.052, 0.034))),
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
        shape: None,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_dog_sane(plan: &Plan) {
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
            assert!(f.ra > 0.0 && f.rb > 0.0 && f.wide > 0.0, "{} flesh {i} non-positive", plan.name);
        }
        for [l, r] in [[0, 1], [2, 3]] {
            let bl = plan.bones[plan.legs[l].foot];
            let br = plan.bones[plan.legs[r].foot];
            assert!((bl.tail.x + br.tail.x).abs() < 1e-4, "{} asymmetric foot", plan.name);
            assert!((bl.tail.y - br.tail.y).abs() < 1e-4);
            assert!((bl.tail.z - br.tail.z).abs() < 1e-4);
        }
        assert!((plan.eyes[0].x + plan.eyes[1].x).abs() < 1e-4, "{} asymmetric eyes", plan.name);
        assert!(plan.mass > 2.0 && plan.mass < 90.0 && plan.mass.is_finite(), "{} bad mass {}", plan.name, plan.mass);
        assert!(plan.shoulder() > 0.15 && plan.shoulder().is_finite());
    }

    #[test]
    fn all_dog_breeds_have_valid_symmetry_bounds_and_distinct_silhouettes() {
        let base = Plan::dog(&Dials::default(), 1);
        let lab = Plan::labrador(1);
        let gsd = Plan::german_shepherd(1);
        let husky = Plan::husky(1);
        let dachshund = Plan::dachshund(1);
        let greyhound = Plan::greyhound(1);
        let bulldog = Plan::bulldog(1);

        for dog in [&base, &lab, &gsd, &husky, &dachshund, &greyhound, &bulldog] {
            assert_dog_sane(dog);
        }

        // Real breed silhouette invariants.
        assert!(greyhound.shoulder() > dachshund.shoulder(), "greyhound must stand taller than dachshund");
        assert!(greyhound.shoulder() > bulldog.shoulder(), "greyhound must stand taller than bulldog");
        let trunk_len = |p: &Plan| (p.bones[CHEST].head - p.bones[PELVIS].head).length().max(1e-4);
        assert!(
            dachshund.shoulder() / trunk_len(&dachshund) < greyhound.shoulder() / trunk_len(&greyhound),
            "dachshund leg/body ratio must be lower than greyhound"
        );
        let muzzle_len = |p: &Plan| (p.bones[HEAD].tail - p.bones[HEAD].head).length();
        assert!(
            muzzle_len(&bulldog) < muzzle_len(&greyhound),
            "bulldog muzzle must be shorter than greyhound"
        );

        // Guard span() against NaN/Inf dials while preserving endpoints.
        assert_eq!(span(0.0, 0.5, 1.0, 2.0), 1.0);
        assert!((span(-1.0, 0.5, 1.0, 2.0) - 0.5).abs() < 1e-6);
        assert!((span(1.0, 0.5, 1.0, 2.0) - 2.0).abs() < 1e-6);
        assert_eq!(span(f32::NAN, 0.5, 1.0, 2.0), 1.0);
        assert_eq!(span(f32::INFINITY, 0.5, 1.0, 2.0), 1.0);
    }
}
