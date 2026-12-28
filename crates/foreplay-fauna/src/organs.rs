//! What is inside: organs, vessels and nerves, each where it lies in that
//! animal.
//!
//! Places are given as an anatomist gives them: at which vertebra or rib, how
//! far to the left or right, and how high between the floor of the belly and
//! the spine. They follow Sisson, *A Text-book of the Veterinary Anatomy*
//! (1914), for the horse, the sheep (for the deer) and the dog (for the
//! hunters), with what is known to differ in each species. Organs press
//! against the wall, the diaphragm and each other. Reproductive organs are
//! left out, as they are for people.

use crate::flesh::{Body, Net, Vertex, carved, field, lie, steepest};
use crate::muscle::{On, surface};
use crate::plan::{Bone, Flesh, Plan, bone, dice};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{PI, TAU};
use std::ops::Range;

#[path = "giraffe_organs.rs"]
mod giraffe;

/// What an organ is made of, which decides how it looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tissue {
    Heart,
    Lung,
    Liver,
    Gall,
    Stomach,
    Gut,
    Colon,
    Spleen,
    Pancreas,
    Kidney,
    Bladder,
    Airway,
    Gullet,
    Gland,
    Brain,
    Tongue,
    Diaphragm,
    Artery,
    Vein,
    Nerve,
    Gill,
    /// The liver of a shark, pale with oil.
    Oil,
    /// Thin bags of air: the air sacs of a bird, the swim bladder of a fish.
    Air,
}

impl Tissue {
    pub(crate) fn colour(self) -> Vec3 {
        match self {
            Self::Heart => vec3(0.30, 0.035, 0.030),
            Self::Lung => vec3(0.66, 0.30, 0.28),
            Self::Liver => vec3(0.150, 0.026, 0.018),
            Self::Gall => vec3(0.080, 0.160, 0.040),
            Self::Stomach => vec3(0.56, 0.27, 0.21),
            Self::Gut => vec3(0.62, 0.31, 0.24),
            Self::Colon => vec3(0.42, 0.24, 0.17),
            Self::Spleen => vec3(0.120, 0.022, 0.040),
            Self::Pancreas => vec3(0.64, 0.42, 0.24),
            Self::Kidney => vec3(0.200, 0.040, 0.030),
            Self::Bladder => vec3(0.60, 0.42, 0.26),
            Self::Airway => vec3(0.66, 0.60, 0.50),
            Self::Gullet => vec3(0.45, 0.17, 0.14),
            Self::Gland => vec3(0.34, 0.09, 0.07),
            Self::Brain => vec3(0.62, 0.40, 0.35),
            Self::Tongue => vec3(0.50, 0.15, 0.14),
            Self::Diaphragm => vec3(0.36, 0.08, 0.06),
            Self::Artery => vec3(0.52, 0.020, 0.018),
            Self::Vein => vec3(0.050, 0.055, 0.260),
            Self::Nerve => vec3(0.72, 0.60, 0.16),
            Self::Gill => vec3(0.46, 0.030, 0.035),
            Self::Oil => vec3(0.40, 0.25, 0.13),
            Self::Air => vec3(0.62, 0.66, 0.70),
        }
    }
}

/// One organ, vessel or nerve in [`Innards::body`].
#[derive(Clone, Debug)]
pub struct Organ {
    pub name: &'static str,
    pub tissue: Tissue,
    /// Its triangles in `body.indices`.
    pub indices: Range<usize>,
    /// Litres it takes up; 0 for a tube.
    pub litres: f32,
}

/// Everything inside one animal, skinned to its bones.
#[derive(Clone, Debug, Default)]
pub struct Innards {
    pub body: Body,
    pub organs: Vec<Organ>,
}

/// Vertebra counted from the first rib, side (1 the left wall, -1 the right),
/// and height (0 the floor, 1 the spine).
pub(crate) type Spot = [f32; 3];

/// Part of an organ: from, to, and the radius at both ends in half chests.
type Blob = (Spot, Spot, f32, f32);

/// What presses an organ into shape.
#[derive(Clone, Copy, PartialEq)]
enum Room {
    /// In front of the diaphragm, or behind it.
    Chest,
    Belly,
}

/// Name, tissue, room, width over depth, which organs make way for it (by
/// name), and its parts.
type Mass = (
    &'static str,
    Tissue,
    Room,
    f32,
    &'static [&'static str],
    &'static [Blob],
);

/// A gut: name, tissue, radius in half chests, how knobbly, and its way.
type Tube = (&'static str, Tissue, f32, f32, &'static [Spot]);

/// Where the small intestine lies in coils: from, to, loops, radius.
type Coils = (Spot, Spot, usize, f32);

/// The inside of one kind of animal.
struct Chart {
    /// Ribs and lumbar vertebrae these places are counted in.
    count: [f32; 2],
    /// Vertebra of the diaphragm at its dome, on the floor, at the side and
    /// under the spine.
    dome: [f32; 4],
    masses: &'static [Mass],
    tubes: &'static [Tube],
    coils: Coils,
    /// Kidneys of many small lobes, like a bunch of grapes.
    grapes: bool,
    /// Weight of an organ in thousandths of the animal's. What is not listed
    /// fills the room it has.
    weights: &'static [(&'static str, f32)],
}

use Room::{Belly, Chest};
use Tissue::*;

const HEART: Mass = (
    "heart",
    Heart,
    Chest,
    1.0,
    &[],
    &[
        ([3.9, -0.02, 0.56], [6.2, 0.16, 0.16], 0.42, 0.21),
        ([3.4, 0.18, 0.70], [4.2, 0.26, 0.62], 0.17, 0.15),
        ([3.3, -0.24, 0.66], [4.3, -0.26, 0.58], 0.19, 0.17),
    ],
);

#[rustfmt::skip]
const HUNTER: Chart = Chart {
    count: [13.0, 7.0],
    dome: [7.4, 8.6, 11.0, 13.4],
    masses: &[
        HEART,
        ("left lung", Lung, Chest, 1.0, &["heart"], &[
            ([1.6, 0.42, 0.62], [3.4, 0.62, 0.55], 0.26, 0.42),
            ([4.8, 0.80, 0.34], [6.0, 0.86, 0.26], 0.34, 0.26),
            ([5.6, 0.62, 0.72], [10.6, 0.62, 0.86], 0.56, 0.26),
        ]),
        ("right lung", Lung, Chest, 1.0, &["heart"], &[
            ([1.4, -0.36, 0.60], [3.4, -0.62, 0.52], 0.28, 0.44),
            ([4.6, -0.82, 0.32], [6.0, -0.86, 0.24], 0.38, 0.28),
            ([5.6, -0.62, 0.72], [10.6, -0.62, 0.86], 0.58, 0.26),
            ([6.8, -0.12, 0.30], [7.4, -0.20, 0.34], 0.20, 0.16),
        ]),
        ("stomach", Stomach, Belly, 1.0, &[], &[
            ([11.4, 0.52, 0.80], [11.8, 0.56, 0.46], 0.34, 0.36),
            ([11.8, 0.56, 0.46], [11.6, 0.18, 0.18], 0.36, 0.23),
            ([11.6, 0.18, 0.18], [10.2, -0.24, 0.34], 0.23, 0.12),
        ]),
        ("liver", Liver, Belly, 1.0, &["stomach"], &[
            ([8.4, 0.10, 0.40], [8.4, -0.10, 0.44], 0.50, 0.52),
            ([8.8, 0.52, 0.34], [9.8, 0.72, 0.28], 0.44, 0.30),
            ([8.8, -0.50, 0.42], [10.4, -0.72, 0.52], 0.48, 0.32),
            ([10.6, -0.56, 0.76], [12.6, -0.50, 0.86], 0.26, 0.15),
        ]),
        ("gall bladder", Gall, Belly, 1.0, &[], &[([9.6, -0.30, 0.12], [10.3, -0.30, 0.24], 0.10, 0.05)]),
        ("spleen", Spleen, Belly, 0.36, &["stomach"], &[
            ([12.4, 0.80, 0.86], [13.4, 0.90, 0.48], 0.13, 0.17),
            ([13.4, 0.90, 0.48], [13.6, 0.78, 0.16], 0.17, 0.20),
        ]),
        ("pancreas", Pancreas, Belly, 1.0, &["stomach"], &[
            ([10.8, -0.36, 0.52], [14.6, -0.56, 0.60], 0.06, 0.05),
            ([10.8, -0.36, 0.52], [13.4, 0.26, 0.70], 0.06, 0.04),
        ]),
        ("right kidney", Kidney, Belly, 0.8, &[], &[([13.5, -0.44, 0.90], [15.0, -0.44, 0.90], 0.155, 0.155)]),
        ("left kidney", Kidney, Belly, 0.8, &[], &[([14.8, 0.44, 0.88], [16.3, 0.44, 0.88], 0.155, 0.155)]),
        ("bladder", Bladder, Belly, 1.0, &[], &[([19.6, 0.0, 0.18], [20.8, 0.0, 0.30], 0.20, 0.10)]),
    ],
    tubes: &[
        ("duodenum", Gut, 0.080, 0.0, &[[10.0, -0.28, 0.38], [10.8, -0.62, 0.50], [13.5, -0.74, 0.56], [16.4, -0.62, 0.62], [17.2, -0.20, 0.66], [15.6, 0.10, 0.64], [14.0, 0.12, 0.56]]),
        ("caecum", Colon, 0.095, 0.25, &[[15.4, -0.34, 0.60], [15.9, -0.52, 0.50], [15.4, -0.40, 0.42], [15.9, -0.30, 0.40]]),
        ("colon", Colon, 0.110, 0.0, &[[15.4, -0.34, 0.62], [14.0, -0.40, 0.68], [13.2, -0.10, 0.68], [13.4, 0.32, 0.66], [15.0, 0.62, 0.70], [18.0, 0.50, 0.76], [20.4, 0.06, 0.86], [22.4, 0.0, 0.90]]),
    ],
    coils: ([13.2, -0.66, 0.06], [19.2, 0.66, 0.50], 15, 0.078),
    grapes: false,
    weights: &[("heart", 8.0), ("liver", 30.0), ("spleen", 2.5), ("pancreas", 2.0), ("right kidney", 2.9), ("left kidney", 2.8), ("brain", 3.3)],
};

/// Bears: no caecum at all, and kidneys of many small ones.
const BEAR: Chart = Chart {
    tubes: &[HUNTER.tubes[0], HUNTER.tubes[2]],
    coils: ([13.0, -0.70, 0.06], [19.4, 0.70, 0.54], 21, 0.074),
    grapes: true,
    weights: &[
        ("heart", 7.0),
        ("liver", 22.0),
        ("spleen", 1.8),
        ("pancreas", 1.6),
        ("right kidney", 2.5),
        ("left kidney", 2.5),
        ("brain", 1.9),
    ],
    ..HUNTER
};

/// Raccoons have no caecum either, and a big brain.
const RACCOON: Chart = Chart {
    tubes: BEAR.tubes,
    coils: BEAR.coils,
    weights: &[
        ("heart", 7.5),
        ("liver", 33.0),
        ("spleen", 3.0),
        ("pancreas", 2.2),
        ("right kidney", 3.4),
        ("left kidney", 3.4),
        ("brain", 5.6),
    ],
    ..HUNTER
};

const LYNX: Chart = Chart {
    weights: &[
        ("heart", 5.0),
        ("liver", 25.0),
        ("spleen", 2.4),
        ("pancreas", 2.0),
        ("right kidney", 4.0),
        ("left kidney", 4.0),
        ("brain", 3.9),
    ],
    ..HUNTER
};

/// One lobe to the left lung and four to the right, and a caecum as large as
/// the stomach, where grain ferments.
#[rustfmt::skip]
const MOUSE: Chart = Chart {
    count: [13.0, 6.0],
    dome: [7.0, 8.4, 10.8, 13.2],
    masses: &[
        HEART,
        ("left lung", Lung, Chest, 1.0, &["heart"], &[
            ([2.0, 0.46, 0.60], [5.0, 0.72, 0.50], 0.30, 0.46),
            ([5.0, 0.68, 0.60], [10.4, 0.62, 0.84], 0.46, 0.24),
        ]),
        HUNTER.masses[2],
        HUNTER.masses[3],
        HUNTER.masses[4],
        HUNTER.masses[5],
        HUNTER.masses[6],
        HUNTER.masses[7],
        ("right kidney", Kidney, Belly, 0.8, &[], &[([13.2, -0.46, 0.88], [14.6, -0.46, 0.88], 0.155, 0.155)]),
        ("left kidney", Kidney, Belly, 0.8, &[], &[([14.6, 0.46, 0.86], [16.0, 0.46, 0.86], 0.155, 0.155)]),
        ("bladder", Bladder, Belly, 1.0, &[], &[([18.0, 0.0, 0.14], [18.6, 0.0, 0.24], 0.17, 0.10)]),
    ],
    tubes: &[
        HUNTER.tubes[0],
        ("caecum", Colon, 0.190, 0.06, &[[15.6, -0.50, 0.40], [16.6, -0.20, 0.22], [16.4, 0.30, 0.18], [15.2, 0.56, 0.26]]),
        ("colon", Colon, 0.085, 0.16, &[[15.4, -0.46, 0.50], [14.0, -0.40, 0.66], [13.4, 0.20, 0.64], [15.0, 0.54, 0.70], [17.6, 0.36, 0.76], [19.2, 0.0, 0.88]]),
    ],
    coils: ([13.0, -0.66, 0.08], [18.0, 0.66, 0.54], 17, 0.070),
    grapes: false,
    weights: &[("heart", 6.0), ("liver", 50.0), ("spleen", 3.5), ("pancreas", 7.0), ("right kidney", 7.2), ("left kidney", 6.8), ("brain", 20.0)],
};

/// A mouse's plan in a slimmer trunk, whose liver reaches farther forward.
const RAT: Chart = Chart {
    dome: [5.8, 7.4, 10.4, 13.2],
    weights: &[("heart", 5.0), ("liver", 34.0), ("spleen", 2.5), ("pancreas", 4.0), ("right kidney", 4.0), ("left kidney", 4.0), ("brain", 8.0)],
    ..MOUSE
};

/// A hare lives on what its caecum brews: the longest and widest part of the
/// gut, wound through the whole belly. The heart is large for a runner.
#[rustfmt::skip]
const HARE: Chart = Chart {
    tubes: &[
        HUNTER.tubes[0],
        ("caecum", Colon, 0.330, 0.10, &[[15.0, -0.52, 0.30], [17.4, -0.30, 0.20], [18.0, 0.26, 0.22], [15.8, 0.46, 0.26], [14.4, 0.10, 0.30], [16.4, -0.12, 0.44]]),
        ("colon", Colon, 0.090, 0.20, &[[15.4, -0.46, 0.56], [14.0, -0.40, 0.70], [13.4, 0.20, 0.66], [15.0, 0.54, 0.70], [17.6, 0.36, 0.76], [19.2, 0.0, 0.88]]),
    ],
    weights: &[("heart", 8.5), ("liver", 30.0), ("spleen", 1.0), ("pancreas", 2.0), ("right kidney", 3.4), ("left kidney", 3.3), ("brain", 8.0)],
    ..MOUSE
};

/// A mouse's plan with the large brain of a squirrel. Heart and liver are what
/// a mammal of 230 g has by the general curves; nobody was found who weighed
/// them in this species.
#[rustfmt::skip]
const SQUIRREL: Chart = Chart {
    weights: &[("heart", 6.0), ("liver", 38.0), ("spleen", 2.0), ("pancreas", 4.0), ("right kidney", 3.4), ("left kidney", 3.3), ("brain", 17.0)],
    ..MOUSE
};

/// The small stomach, the comma of the caecum and the doubled great colon. A
/// horse has no gall bladder.
#[rustfmt::skip]
const HORSE: Chart = Chart {
    count: [18.0, 6.0],
    dome: [7.6, 9.0, 14.0, 18.2],
    masses: &[
        HEART,
        ("left lung", Lung, Chest, 1.0, &["heart"], &[
            ([1.8, 0.42, 0.62], [4.2, 0.62, 0.55], 0.26, 0.42),
            ([5.4, 0.62, 0.60], [14.6, 0.62, 0.90], 0.56, 0.16),
        ]),
        ("right lung", Lung, Chest, 1.0, &["heart"], &[
            ([1.6, -0.38, 0.62], [4.2, -0.62, 0.55], 0.28, 0.44),
            ([5.4, -0.62, 0.60], [14.6, -0.62, 0.90], 0.58, 0.17),
            ([7.0, -0.12, 0.34], [7.6, -0.20, 0.38], 0.18, 0.14),
        ]),
        ("stomach", Stomach, Belly, 1.0, &[], &[
            ([15.0, 0.52, 0.88], [13.2, 0.46, 0.64], 0.22, 0.27),
            ([13.2, 0.46, 0.64], [11.2, -0.16, 0.50], 0.27, 0.11),
        ]),
        ("liver", Liver, Belly, 1.0, &["stomach"], &[
            ([8.8, -0.10, 0.48], [11.0, -0.56, 0.60], 0.36, 0.38),
            ([11.0, -0.66, 0.62], [15.4, -0.72, 0.84], 0.34, 0.13),
            ([8.8, 0.10, 0.46], [9.8, 0.60, 0.42], 0.34, 0.20),
        ]),
        ("spleen", Spleen, Belly, 0.30, &["stomach"], &[
            ([17.4, 0.84, 0.92], [14.4, 0.92, 0.62], 0.26, 0.17),
            ([14.4, 0.92, 0.62], [10.6, 0.90, 0.34], 0.17, 0.05),
        ]),
        ("pancreas", Pancreas, Belly, 1.0, &["stomach"], &[
            ([15.4, -0.42, 0.78], [17.2, -0.20, 0.88], 0.08, 0.06),
            ([15.4, -0.42, 0.78], [15.8, 0.26, 0.84], 0.07, 0.04),
        ]),
        ("right kidney", Kidney, Belly, 0.9, &[], &[([16.8, -0.42, 0.93], [18.4, -0.42, 0.93], 0.13, 0.13)]),
        ("left kidney", Kidney, Belly, 0.7, &[], &[([18.2, 0.38, 0.92], [20.6, 0.38, 0.92], 0.11, 0.11)]),
        ("bladder", Bladder, Belly, 1.0, &[], &[([23.0, 0.0, 0.24], [24.0, 0.0, 0.34], 0.17, 0.10)]),
    ],
    tubes: &[
        ("duodenum", Gut, 0.080, 0.0, &[[11.0, -0.24, 0.54], [12.6, -0.60, 0.66], [16.0, -0.70, 0.84], [19.4, -0.50, 0.90], [20.0, 0.10, 0.88], [18.8, 0.30, 0.84]]),
        ("caecum", Colon, 0.260, 0.09, &[[17.0, -0.56, 0.80], [19.6, -0.62, 0.74], [20.4, -0.64, 0.50], [18.0, -0.50, 0.26], [14.6, -0.24, 0.17], [11.4, 0.02, 0.14]]),
        ("great colon", Colon, 0.250, 0.07, &[[18.0, -0.66, 0.56], [15.0, -0.72, 0.36], [11.6, -0.56, 0.20], [9.8, 0.0, 0.18], [11.6, 0.50, 0.19], [16.0, 0.62, 0.22], [21.4, 0.50, 0.32], [22.0, 0.46, 0.46], [19.0, 0.56, 0.50], [14.0, 0.52, 0.44], [10.4, 0.10, 0.42], [12.0, -0.40, 0.46], [15.4, -0.30, 0.66]]),
        ("small colon", Colon, 0.095, 0.24, &[[15.6, -0.14, 0.72], [17.4, 0.36, 0.80], [19.4, 0.66, 0.70], [20.4, 0.36, 0.62], [21.6, 0.56, 0.72], [22.2, 0.10, 0.80], [24.4, 0.0, 0.90]]),
    ],
    coils: ([15.4, 0.02, 0.56], [22.4, 0.74, 0.84], 15, 0.080),
    grapes: false,
    weights: &[("heart", 7.6), ("stomach", 22.0), ("liver", 10.5), ("spleen", 2.2), ("pancreas", 0.7), ("right kidney", 1.4), ("left kidney", 1.35), ("brain", 1.3)],
};

/// A fed riding horse. The stomach lies high on the left, narrowing across
/// the midline to the pylorus. See the pre-tube scans in Animals 12 (2022),
/// 3433, table 1, and Sisson (1914) for the adjoining viscera. Rib stations,
/// depths and radii are estimates. Keep the original organ weight targets.
#[rustfmt::skip]
const RIDING_HORSE: Chart = Chart {
    masses: &[
        HEART, HORSE.masses[1], HORSE.masses[2], // lungs
        ("stomach", Stomach, Belly, 0.87, &[], &[
            ([14.5, 0.49, 0.82], [13.2, 0.42, 0.74], 0.22, 0.27),
            ([13.2, 0.42, 0.74], [11.8, -0.16, 0.64], 0.27, 0.10),
        ]),
        // The broad right lobe reaches back under the kidney. The left
        // lobe fits between stomach and diaphragm.
        ("liver", Liver, Belly, 0.86, &["stomach"], &[
            ([9.9, -0.13, 0.51], [12.3, -0.54, 0.63], 0.30, 0.34),
            ([12.3, -0.54, 0.63], [15.3, -0.58, 0.78], 0.30, 0.15),
            ([9.9, 0.03, 0.52], [11.0, 0.42, 0.49], 0.27, 0.15),
        ]),
        // Base beside the left kidney, tapering forward along the ribs.
        ("spleen", Spleen, Belly, 0.48, &["stomach"], &[
            ([18.5, 0.73, 0.83], [16.6, 0.85, 0.67], 0.25, 0.20),
            ([16.6, 0.85, 0.67], [12.6, 0.82, 0.43], 0.20, 0.07),
        ]),
        HORSE.masses[6], HORSE.masses[7], HORSE.masses[8], HORSE.masses[9], // pancreas, kidneys, bladder
    ],
    tubes: &[
        HORSE.tubes[0], HORSE.tubes[1], // duodenum, caecum
        ("great colon", Colon, 0.250, 0.07, &[
            // Right ventral limb, sternal flexure and left ventral limb.
            [18.0, -0.66, 0.56], [15.0, -0.72, 0.34], [11.6, -0.56, 0.18],
            [9.8, 0.0, 0.16], [11.6, 0.50, 0.16], [16.0, 0.62, 0.19],
            // Turn at the pelvis. The dorsal limb returns below the stomach
            // and bends right at the diaphragm before rising under the liver.
            [21.4, 0.50, 0.27], [22.0, 0.46, 0.46], [19.0, 0.56, 0.47],
            [15.2, 0.62, 0.39], [12.5, 0.25, 0.33], [12.9, -0.28, 0.35],
            [15.8, -0.35, 0.54],
        ]),
        HORSE.tubes[3], // small colon
    ],
    coils: ([17.2, -0.20, 0.60], [23.2, 0.56, 0.83], 15, 0.080),
    ..HORSE
};

/// The paunch fills the left half and pushes the left kidney over the middle.
/// Deer have no gall bladder.
#[rustfmt::skip]
const DEER: Chart = Chart {
    count: [13.0, 6.0],
    dome: [6.6, 7.8, 10.8, 13.2],
    masses: &[
        HEART,
        HUNTER.masses[1],
        HUNTER.masses[2],
        ("rumen", Stomach, Belly, 1.0, &[], &[
            ([9.0, 0.42, 0.70], [17.0, 0.42, 0.70], 0.56, 0.52),
            ([10.2, 0.32, 0.32], [16.8, 0.28, 0.30], 0.50, 0.46),
        ]),
        ("reticulum", Stomach, Belly, 1.0, &["rumen"], &[([7.6, 0.10, 0.24], [8.2, 0.12, 0.34], 0.28, 0.30)]),
        ("omasum", Stomach, Belly, 0.8, &["rumen"], &[([9.4, -0.36, 0.44], [10.0, -0.40, 0.46], 0.17, 0.17)]),
        ("abomasum", Stomach, Belly, 1.0, &["rumen"], &[
            ([9.0, -0.24, 0.12], [11.6, -0.50, 0.12], 0.17, 0.19),
            ([11.6, -0.50, 0.12], [13.2, -0.72, 0.32], 0.16, 0.08),
        ]),
        ("liver", Liver, Belly, 1.0, &["omasum"], &[
            ([7.6, -0.34, 0.48], [9.4, -0.62, 0.66], 0.36, 0.34),
            ([9.4, -0.66, 0.70], [12.2, -0.62, 0.88], 0.32, 0.14),
        ]),
        ("spleen", Spleen, Belly, 0.30, &["rumen"], &[([12.6, 0.80, 0.92], [9.6, 0.90, 0.66], 0.20, 0.09)]),
        ("pancreas", Pancreas, Belly, 1.0, &["rumen"], &[([11.6, -0.30, 0.74], [13.6, -0.50, 0.78], 0.06, 0.05)]),
        ("right kidney", Kidney, Belly, 0.8, &[], &[([13.0, -0.50, 0.92], [14.4, -0.50, 0.92], 0.13, 0.13)]),
        ("left kidney", Kidney, Belly, 0.8, &[], &[([15.4, -0.20, 0.90], [16.8, -0.20, 0.90], 0.13, 0.13)]),
        ("bladder", Bladder, Belly, 1.0, &[], &[([18.4, 0.0, 0.24], [19.2, 0.0, 0.34], 0.15, 0.09)]),
    ],
    tubes: &[
        ("duodenum", Gut, 0.060, 0.0, &[[13.2, -0.72, 0.36], [12.0, -0.66, 0.60], [14.6, -0.76, 0.76], [17.6, -0.50, 0.80], [17.0, -0.24, 0.70], [14.4, -0.30, 0.66]]),
        ("caecum", Colon, 0.120, 0.0, &[[15.6, -0.56, 0.62], [17.0, -0.66, 0.56], [18.6, -0.42, 0.62]]),
        ("coiled colon", Colon, 0.062, 0.0, &[[15.6, -0.56, 0.62], [13.6, -0.62, 0.52], [13.4, -0.68, 0.30], [15.0, -0.70, 0.16], [16.6, -0.70, 0.30], [16.0, -0.70, 0.48], [14.6, -0.72, 0.46], [14.4, -0.72, 0.32], [15.4, -0.72, 0.30], [15.2, -0.60, 0.40], [14.0, -0.50, 0.60], [14.4, -0.24, 0.74], [17.0, -0.02, 0.84], [19.2, 0.0, 0.90]]),
    ],
    coils: ([12.4, -0.86, 0.04], [18.6, -0.10, 0.46], 20, 0.055),
    grapes: false,
    weights: &[("rumen", 80.0), ("heart", 9.0), ("liver", 17.0), ("spleen", 2.0), ("pancreas", 1.2), ("right kidney", 1.5), ("left kidney", 1.5), ("brain", 3.0)],
};

/// Cattle and bison: a deer's four stomachs with a larger third one, a gall
/// bladder, and kidneys in lobes.
#[rustfmt::skip]
const OX: Chart = Chart {
    masses: &[
        HEART,
        HUNTER.masses[1],
        HUNTER.masses[2],
        DEER.masses[3],
        DEER.masses[4],
        ("omasum", Stomach, Belly, 0.8, &["rumen"], &[([9.2, -0.38, 0.40], [10.2, -0.42, 0.42], 0.25, 0.25)]),
        DEER.masses[6],
        DEER.masses[7],
        DEER.masses[8],
        DEER.masses[9],
        DEER.masses[10],
        DEER.masses[11],
        DEER.masses[12],
        ("gall bladder", Gall, Belly, 1.0, &[], &[([10.4, -0.74, 0.44], [11.2, -0.76, 0.32], 0.05, 0.08)]),
    ],
    grapes: true,
    weights: &[("heart", 4.5), ("liver", 13.0), ("spleen", 1.7), ("pancreas", 0.8), ("right kidney", 1.0), ("left kidney", 1.0), ("brain", 0.8)],
    ..DEER
};

const BUFFALO: Chart = Chart { grapes: false, ..OX };

/// Pigs: one stomach like ours, and a colon wound into a cone that hangs in
/// the left of the belly, down on the outside and up again inside.
#[rustfmt::skip]
const PIG: Chart = Chart {
    count: [14.0, 6.0],
    dome: [7.0, 8.4, 11.4, 14.2],
    tubes: &[
        HUNTER.tubes[0],
        ("caecum", Colon, 0.150, 0.16, &[[16.4, 0.40, 0.66], [17.2, 0.46, 0.44], [17.8, 0.30, 0.20]]),
        ("spiral colon", Colon, 0.098, 0.12, &[
            [16.2, 0.36, 0.68], [14.6, 0.66, 0.66], [13.2, 0.36, 0.64], [14.4, 0.04, 0.60], [16.2, 0.32, 0.54],
            [14.8, 0.62, 0.48], [13.4, 0.36, 0.44], [14.6, 0.10, 0.40], [15.9, 0.32, 0.34], [14.8, 0.54, 0.28],
            [13.8, 0.34, 0.22], [14.8, 0.22, 0.16], [15.2, 0.32, 0.24], [14.6, 0.36, 0.40], [14.8, 0.34, 0.58],
        ]),
        ("colon", Colon, 0.080, 0.0, &[[14.8, 0.34, 0.62], [13.4, 0.00, 0.72], [14.6, -0.20, 0.78], [18.0, 0.10, 0.82], [20.0, 0.0, 0.90]]),
    ],
    coils: ([13.2, -0.70, 0.06], [18.6, 0.04, 0.50], 17, 0.066),
    weights: &[("heart", 3.6), ("liver", 16.0), ("spleen", 1.5), ("pancreas", 1.0), ("right kidney", 1.5), ("left kidney", 1.5), ("brain", 0.7)],
    ..HUNTER
};

#[rustfmt::skip]
const BOAR: Chart = Chart {
    masses: &[
        HUNTER.masses[0],
        HUNTER.masses[1],
        HUNTER.masses[2],
        HUNTER.masses[3],
        // A boar is as deep as a sow but flat: its liver reaches farther back.
        ("liver", Liver, Belly, 1.0, &["stomach"], &[
            ([8.4, 0.10, 0.44], [9.8, -0.16, 0.48], 0.78, 0.80),
            ([8.8, 0.52, 0.36], [11.6, 0.70, 0.32], 0.66, 0.44),
            ([8.8, -0.50, 0.44], [12.8, -0.70, 0.54], 0.74, 0.56),
            ([10.6, -0.56, 0.76], [14.0, -0.50, 0.84], 0.44, 0.28),
        ]),
        HUNTER.masses[5],
        HUNTER.masses[6],
        HUNTER.masses[7],
        HUNTER.masses[8],
        HUNTER.masses[9],
        HUNTER.masses[10],
    ],
    weights: &[("heart", 6.0), ("liver", 20.0), ("spleen", 2.0), ("pancreas", 1.2), ("right kidney", 1.7), ("left kidney", 1.7), ("brain", 1.6)],
    ..PIG
};

/// A hippopotamus chews no cud, yet keeps its grass in a stomach of three
/// rooms, longer than a man: a blind sac on the right, a great forestomach and
/// a long glandular one behind it. No caecum, kidneys of many lobes, and a
/// brain of only 600 grams (Langer 1988; Clauss and others 2004).
#[rustfmt::skip]
const HIPPO: Chart = Chart {
    count: [15.0, 4.0],
    dome: [7.0, 8.4, 12.0, 14.8],
    masses: &[
        HEART,
        ("left lung", Lung, Chest, 1.0, &["heart"], &[
            ([1.6, 0.42, 0.66], [3.6, 0.62, 0.60], 0.22, 0.34),
            ([5.0, 0.64, 0.66], [12.6, 0.62, 0.90], 0.44, 0.14),
        ]),
        ("right lung", Lung, Chest, 1.0, &["heart"], &[
            ([1.6, -0.38, 0.66], [3.6, -0.62, 0.60], 0.24, 0.36),
            ([5.0, -0.64, 0.66], [12.6, -0.62, 0.90], 0.46, 0.15),
        ]),
        ("forestomach", Stomach, Belly, 1.0, &[], &[
            ([9.4, 0.30, 0.42], [15.6, 0.40, 0.46], 0.44, 0.40),
        ]),
        ("blind sac", Stomach, Belly, 1.0, &["forestomach"], &[
            ([9.2, -0.16, 0.60], [13.0, -0.42, 0.62], 0.26, 0.22),
        ]),
        ("glandular stomach", Stomach, Belly, 1.0, &["forestomach"], &[
            ([15.6, 0.30, 0.20], [11.4, -0.36, 0.14], 0.20, 0.13),
        ]),
        ("liver", Liver, Belly, 1.0, &["blind sac"], &[
            ([8.2, -0.20, 0.46], [10.4, -0.66, 0.50], 0.30, 0.28),
            ([10.4, -0.70, 0.56], [13.4, -0.74, 0.78], 0.24, 0.12),
        ]),
        ("spleen", Spleen, Belly, 0.30, &["forestomach"], &[([14.6, 0.84, 0.86], [11.4, 0.92, 0.60], 0.16, 0.09)]),
        ("pancreas", Pancreas, Belly, 1.0, &["forestomach"], &[([12.6, -0.30, 0.78], [15.0, -0.50, 0.80], 0.06, 0.05)]),
        ("right kidney", Kidney, Belly, 0.8, &[], &[([14.6, -0.44, 0.92], [16.2, -0.44, 0.92], 0.12, 0.12)]),
        ("left kidney", Kidney, Belly, 0.8, &[], &[([15.4, 0.40, 0.92], [17.0, 0.40, 0.92], 0.12, 0.12)]),
        ("bladder", Bladder, Belly, 1.0, &[], &[([18.6, 0.0, 0.24], [19.4, 0.0, 0.34], 0.14, 0.09)]),
    ],
    tubes: &[
        ("duodenum", Gut, 0.055, 0.0, &[[11.4, -0.44, 0.18], [12.4, -0.72, 0.40], [15.0, -0.74, 0.66], [17.4, -0.46, 0.76], [16.6, -0.16, 0.68]]),
        ("colon", Colon, 0.075, 0.0, &[[17.6, -0.52, 0.50], [15.4, -0.60, 0.72], [14.6, -0.10, 0.80], [16.4, 0.40, 0.78], [18.4, 0.30, 0.82], [19.4, 0.0, 0.90]]),
    ],
    coils: ([13.0, -0.80, 0.06], [18.4, 0.62, 0.44], 23, 0.050),
    grapes: true,
    weights: &[("heart", 4.0), ("left lung", 21.0), ("right lung", 25.0), ("liver", 13.0), ("spleen", 1.6), ("pancreas", 1.0), ("right kidney", 1.3), ("left kidney", 1.3), ("brain", 0.40)],
};

/// An elephant ferments its food behind the stomach, as a horse does, in a
/// great caecum and colon. Its brain is the heaviest of any land animal, 4.8 kg;
/// heart and liver after Shoshani 1982, the others a guess.
#[rustfmt::skip]
const ELEPHANT: Chart = Chart {
    count: [20.0, 3.0],
    weights: &[("heart", 4.6), ("stomach", 12.0), ("liver", 16.0), ("spleen", 1.6), ("pancreas", 0.6), ("right kidney", 1.6), ("left kidney", 1.6), ("brain", 0.87)],
    ..HORSE
};

/// A crocodile's heart has four rooms, like a mammal's, and lies between the
/// lungs in front of the liver. No diaphragm: a sheet behind the lungs is
/// pulled back with the liver by a muscle from the hips, and that is how it
/// breathes. The stomach is a round gizzard with stones in it, on the left;
/// there is no caecum and no bladder. Weights after Huchzermeyer 2003 where he
/// gives them; the pancreas and the kidneys are a guess.
#[rustfmt::skip]
const CROC: Chart = Chart {
    count: [12.0, 5.0],
    dome: [6.6, 7.4, 7.8, 9.2],
    masses: &[
        ("heart", Heart, Chest, 1.0, &[], &[
            ([3.9, -0.02, 0.44], [5.4, 0.06, 0.20], 0.24, 0.15),
            ([3.5, 0.16, 0.54], [4.1, 0.20, 0.46], 0.12, 0.10),
            ([3.5, -0.18, 0.54], [4.1, -0.20, 0.46], 0.13, 0.11),
        ]),
        ("left lung", Lung, Chest, 1.0, &["heart"], &[
            ([1.6, 0.36, 0.66], [3.2, 0.52, 0.64], 0.16, 0.26),
            ([3.2, 0.52, 0.64], [6.8, 0.50, 0.72], 0.30, 0.22),
        ]),
        ("right lung", Lung, Chest, 1.0, &["heart"], &[
            ([1.6, -0.36, 0.66], [3.2, -0.52, 0.64], 0.16, 0.27),
            ([3.2, -0.52, 0.64], [6.9, -0.50, 0.72], 0.31, 0.23),
        ]),
        ("stomach", Stomach, Belly, 0.85, &[], &[
            ([9.6, 0.40, 0.46], [10.9, 0.44, 0.42], 0.34, 0.32),
            ([10.4, 0.10, 0.26], [10.0, -0.10, 0.30], 0.12, 0.09),
        ]),
        ("liver", Liver, Belly, 1.0, &["stomach"], &[
            ([7.4, 0.42, 0.36], [8.4, 0.56, 0.34], 0.24, 0.18),
            ([7.4, -0.40, 0.36], [9.4, -0.56, 0.38], 0.28, 0.20),
            ([7.3, 0.30, 0.44], [7.3, -0.30, 0.44], 0.10, 0.10),
        ]),
        ("gall bladder", Gall, Belly, 1.0, &[], &[([9.4, -0.34, 0.22], [10.2, -0.36, 0.26], 0.07, 0.045)]),
        ("spleen", Spleen, Belly, 0.6, &["stomach"], &[([11.4, 0.06, 0.62], [12.4, 0.04, 0.60], 0.07, 0.05)]),
        ("pancreas", Pancreas, Belly, 1.0, &["stomach"], &[([10.6, -0.30, 0.44], [12.6, -0.40, 0.44], 0.05, 0.04)]),
        ("right kidney", Kidney, Belly, 0.7, &[], &[([14.6, -0.26, 0.90], [17.4, -0.24, 0.90], 0.10, 0.085)]),
        ("left kidney", Kidney, Belly, 0.7, &[], &[([14.6, 0.26, 0.90], [17.4, 0.24, 0.90], 0.10, 0.085)]),
    ],
    tubes: &[
        ("duodenum", Gut, 0.055, 0.0, &[[10.0, -0.14, 0.30], [11.2, -0.52, 0.30], [13.0, -0.60, 0.44], [11.6, -0.50, 0.56], [13.2, -0.34, 0.62]]),
        ("colon", Colon, 0.085, 0.0, &[[14.8, 0.20, 0.56], [16.2, 0.06, 0.62], [17.6, 0.0, 0.60]]),
    ],
    coils: ([11.4, -0.66, 0.08], [15.4, 0.66, 0.50], 13, 0.050),
    grapes: false,
    weights: &[("heart", 1.8), ("left lung", 5.5), ("right lung", 6.0), ("liver", 11.0), ("stomach", 9.0), ("spleen", 0.9), ("pancreas", 0.9), ("right kidney", 1.6), ("left kidney", 1.6), ("brain", 0.08)],
};

/// Name, tissue, on both sides, radius in hip heights at start and end, and
/// the way: inside the trunk, or on a bone (how far along, and how far off it
/// to the outside, up and ahead, in hip heights).
type Line = (&'static str, Tissue, bool, [f32; 2], &'static [Way]);

#[derive(Clone, Copy)]
enum Way {
    In(Spot),
    By(bool, On, f32, [f32; 3]),
}

use On::{Blade, Cannon, Foot, Lower, Trunk, Upper};
use Way::{By, In};
use bone::{HEAD, NAPE, NECK};

/// Counted in the ribs and vertebrae of a dog.
#[rustfmt::skip]
const LINES: &[Line] = &[
    ("windpipe", Airway, false, [0.019, 0.018], &[By(true, Trunk(HEAD), 0.10, [0.0, -0.090, 0.0]), By(true, Trunk(NAPE), 0.75, [0.0, -0.095, 0.0]), By(true, Trunk(NAPE), 0.05, [0.0, -0.110, 0.0]), By(true, Trunk(NECK), 0.40, [0.0, -0.125, 0.0]), In([0.6, 0.0, 0.70]), In([2.6, 0.0, 0.76]), In([4.9, 0.0, 0.76])]),
    ("bronchus", Airway, true, [0.013, 0.005], &[In([4.7, 0.0, 0.76]), In([5.6, 0.22, 0.74]), In([7.2, 0.45, 0.76]), In([9.0, 0.55, 0.82])]),
    ("gullet", Gullet, false, [0.011, 0.012], &[By(true, Trunk(HEAD), 0.10, [0.0, -0.065, 0.0]), By(true, Trunk(NAPE), 0.40, [0.018, -0.075, 0.0]), By(true, Trunk(NECK), 0.40, [0.026, -0.095, 0.0]), In([0.8, 0.10, 0.84]), In([4.0, 0.06, 0.90]), In([8.0, 0.05, 0.82]), In([10.6, 0.16, 0.78])]),
    ("thyroid", Gland, true, [0.008, 0.007], &[By(true, Trunk(NAPE), 0.62, [0.024, -0.095, 0.0]), By(true, Trunk(NAPE), 0.40, [0.024, -0.098, 0.0])]),
    ("spinal cord", Nerve, false, [0.0095, 0.0070], &[By(true, Trunk(HEAD), 0.03, [0.0, 0.020, 0.0]), By(true, Trunk(NAPE), 0.50, [0.0, 0.030, 0.0]), By(true, Trunk(NECK), 0.50, [0.0, 0.030, 0.0]), By(true, Trunk(bone::CHEST), 0.50, [0.0, 0.026, 0.0]), By(true, Trunk(bone::LOIN), 0.50, [0.0, 0.026, 0.0]), By(true, Trunk(bone::PELVIS), 0.20, [0.0, 0.024, 0.0])]),
    // Arteries: out of the heart, over, and back along the spine.
    ("aorta", Artery, false, [0.017, 0.0095], &[In([4.0, 0.02, 0.58]), In([3.4, 0.05, 0.80]), In([4.6, 0.12, 0.96]), In([7.0, 0.08, 0.99]), In([13.0, 0.05, 1.0]), In([19.6, 0.04, 1.0])]),
    ("lung artery", Artery, true, [0.0125, 0.0050], &[In([3.7, 0.08, 0.62]), In([4.6, 0.12, 0.74]), In([5.8, 0.34, 0.68]), In([8.4, 0.58, 0.74])]),
    ("coeliac artery", Artery, false, [0.0065, 0.0035], &[In([13.6, 0.04, 0.98]), In([13.2, 0.06, 0.80]), In([11.8, 0.20, 0.66])]),
    ("mesenteric artery", Artery, false, [0.0065, 0.0030], &[In([14.4, 0.04, 0.98]), In([15.0, 0.0, 0.72]), In([16.6, -0.05, 0.42])]),
    ("kidney artery", Artery, true, [0.0050, 0.0040], &[In([14.7, 0.04, 0.99]), In([14.9, 0.34, 0.92])]),
    ("carotid artery", Artery, true, [0.0075, 0.0055], &[In([3.2, 0.04, 0.80]), In([1.0, 0.06, 0.74]), By(true, Trunk(NECK), 0.40, [0.032, -0.100, 0.0]), By(true, Trunk(NAPE), 0.30, [0.034, -0.085, 0.0]), By(true, Trunk(HEAD), 0.10, [0.040, -0.060, 0.0])]),
    ("artery of the arm", Artery, true, [0.0085, 0.0030], &[In([2.6, 0.10, 0.78]), In([0.9, 0.45, 0.62]), By(true, Upper, 0.15, [-0.030, 0.0, -0.010]), By(true, Upper, 0.80, [-0.026, 0.0, 0.010]), By(true, Lower, 0.30, [-0.020, 0.0, -0.020]), By(true, Lower, 0.90, [-0.012, 0.0, -0.022]), By(true, Cannon, 0.60, [-0.004, 0.0, -0.020]), By(true, Foot, 0.30, [0.0, 0.0, -0.012])]),
    ("artery of the thigh", Artery, true, [0.0085, 0.0030], &[In([19.4, 0.04, 1.0]), In([20.6, 0.42, 0.86]), By(false, Upper, 0.20, [-0.045, 0.0, 0.030]), By(false, Upper, 0.80, [-0.030, 0.0, -0.025]), By(false, Lower, 0.10, [0.0, 0.0, -0.032]), By(false, Lower, 0.35, [0.018, 0.0, 0.020]), By(false, Lower, 0.92, [0.004, 0.0, 0.024]), By(false, Cannon, 0.60, [0.004, 0.010, 0.016]), By(false, Foot, 0.30, [0.0, 0.010, 0.0])]),
    // Veins.
    ("hollow vein, rear", Vein, false, [0.0150, 0.0100], &[In([4.6, -0.20, 0.62]), In([7.2, -0.20, 0.62]), In([9.6, -0.22, 0.84]), In([13.0, -0.08, 0.98]), In([19.6, -0.06, 0.98])]),
    ("hollow vein, front", Vein, false, [0.0145, 0.0120], &[In([3.6, -0.20, 0.68]), In([0.8, -0.06, 0.68])]),
    ("portal vein", Vein, false, [0.0085, 0.0070], &[In([15.2, -0.02, 0.62]), In([12.6, -0.12, 0.70]), In([10.0, -0.16, 0.52])]),
    ("jugular vein", Vein, true, [0.0100, 0.0065], &[In([0.8, 0.05, 0.68]), By(true, Trunk(NECK), 0.45, [0.050, -0.120, 0.0]), By(true, Trunk(NAPE), 0.30, [0.056, -0.100, 0.0]), By(true, Trunk(HEAD), 0.14, [0.060, -0.090, 0.0])]),
    ("vein of the arm", Vein, true, [0.0085, 0.0035], &[In([1.2, 0.20, 0.66]), In([0.8, 0.50, 0.56]), By(true, Upper, 0.55, [0.0, 0.0, 0.048]), By(true, Lower, 0.15, [-0.006, 0.0, 0.040]), By(true, Lower, 0.85, [-0.012, 0.0, 0.026]), By(true, Cannon, 0.60, [-0.004, 0.0, 0.020]), By(true, Foot, 0.30, [0.0, 0.0, 0.010])]),
    ("vein of the leg", Vein, true, [0.0085, 0.0035], &[In([19.4, -0.06, 0.98]), In([20.6, 0.38, 0.82]), By(false, Upper, 0.30, [-0.050, 0.0, 0.020]), By(false, Upper, 0.85, [-0.034, 0.0, -0.012]), By(false, Lower, 0.50, [0.020, 0.0, -0.030]), By(false, Lower, 0.92, [0.020, 0.0, 0.0]), By(false, Cannon, 0.60, [0.014, 0.010, 0.010]), By(false, Foot, 0.30, [0.008, 0.010, 0.0])]),
    // Nerves.
    ("vagus nerve", Nerve, true, [0.0032, 0.0022], &[By(true, Trunk(HEAD), 0.08, [0.030, -0.030, 0.0]), By(true, Trunk(NAPE), 0.30, [0.028, -0.078, 0.0]), By(true, Trunk(NECK), 0.40, [0.026, -0.090, 0.0]), In([1.4, 0.12, 0.80]), In([5.0, 0.14, 0.82]), In([10.4, 0.18, 0.80])]),
    ("optic nerve", Nerve, true, [0.0040, 0.0040], &[By(true, Trunk(HEAD), 0.22, [0.010, 0.0, 0.0]), By(true, Trunk(HEAD), 0.34, [0.034, 0.0, 0.0])]),
    ("radial nerve", Nerve, true, [0.0048, 0.0022], &[By(true, Trunk(NECK), 0.05, [0.030, -0.010, 0.0]), In([0.8, 0.62, 0.72]), By(true, Upper, 0.30, [0.0, 0.0, -0.030]), By(true, Upper, 0.75, [0.034, 0.0, 0.0]), By(true, Lower, 0.20, [0.024, 0.0, 0.022]), By(true, Lower, 0.90, [0.010, 0.0, 0.024]), By(true, Cannon, 0.60, [0.006, 0.0, 0.018])]),
    ("median nerve", Nerve, true, [0.0045, 0.0022], &[By(true, Trunk(bone::CHEST), 0.97, [0.030, -0.020, 0.0]), In([1.1, 0.60, 0.64]), By(true, Upper, 0.50, [-0.034, 0.0, 0.0]), By(true, Lower, 0.20, [-0.024, 0.0, -0.012]), By(true, Lower, 0.90, [-0.006, 0.0, -0.026]), By(true, Cannon, 0.70, [0.002, 0.0, -0.022])]),
    ("sciatic nerve", Nerve, true, [0.0062, 0.0030], &[By(false, Trunk(bone::PELVIS), 0.35, [0.030, -0.020, 0.0]), By(false, Upper, 0.02, [0.030, 0.030, -0.075]), By(false, Upper, 0.50, [0.012, 0.0, -0.055]), By(false, Upper, 0.95, [0.004, 0.0, -0.045]), By(false, Lower, 0.45, [-0.010, 0.0, -0.035]), By(false, Lower, 0.92, [-0.012, 0.0, -0.030]), By(false, Cannon, 0.55, [-0.004, 0.0, -0.020])]),
    ("fibular nerve", Nerve, true, [0.0036, 0.0020], &[By(false, Upper, 0.80, [0.020, 0.0, -0.045]), By(false, Lower, 0.08, [0.036, 0.0, -0.010]), By(false, Lower, 0.45, [0.022, 0.0, 0.020]), By(false, Lower, 0.95, [0.006, 0.0, 0.028]), By(false, Cannon, 0.60, [0.004, 0.0, 0.018])]),
    ("femoral nerve", Nerve, true, [0.0045, 0.0024], &[In([18.6, 0.22, 0.98]), In([20.4, 0.50, 0.84]), By(false, Upper, 0.30, [-0.020, 0.0, 0.040])]),
];

const ROWS: usize = 90;
const COLUMNS: usize = 20;

/// The hollow of the trunk, measured from one plan.
pub(crate) struct Trunkful<'a> {
    plan: &'a Plan,
    chart: &'a Chart,
    flesh: Vec<Flesh>,
    /// Where the first rib, the last rib and the last loin vertebra are.
    marks: [f32; 3],
    /// Half the width of the chest at the heart.
    unit: f32,
    /// The hollow, slice by slice between two ends: floor and roof, and half
    /// its width from the floor up.
    ends: [f32; 2],
    table: Vec<([f32; 2], [f32; COLUMNS])>,
}

impl Trunkful<'_> {
    fn new<'a>(plan: &'a Plan, chart: &'a Chart) -> Trunkful<'a> {
        use bone::{CHEST, LOIN, PELVIS};
        let b = &plan.bones;
        // The same line of ribs the skeleton has.
        let first = b[CHEST].tail.z - 0.06 * plan.hip;
        let last = b[LOIN].head.z * 0.72 + b[LOIN].tail.z * 0.28;
        let sacrum = b[PELVIS].head.lerp(b[PELVIS].tail, 0.12).z;
        let mut new = Trunkful {
            plan,
            chart,
            flesh: [PELVIS, LOIN, CHEST].map(|id| plan.on(id)).concat(),
            marks: [first, last, sacrum.min(last - 0.2 * plan.hip)],
            unit: 1.0,
            ends: [b[PELVIS].tail.z, b[CHEST].tail.z + 0.05 * plan.hip],
            table: Vec::new(),
        };
        let [from, to] = new.ends;
        new.table = (0..ROWS)
            .map(|i| {
                let z = from + (to - from) * i as f32 / (ROWS - 1) as f32;
                let rise = new.measure_rise(z);
                let wide = |j: usize| new.measure_wall(z, rise, j as f32 / (COLUMNS - 1) as f32);
                (rise, std::array::from_fn(wide))
            })
            .collect();
        new.unit = new.wall(new.z(4.5), 0.45);
        new
    }

    /// Ribs, and vertebrae of the loin.
    pub(crate) fn count(&self) -> [f32; 2] {
        self.chart.count
    }

    /// Where each gut runs at first.
    pub(crate) fn gut_ways(&self) -> Vec<(&'static str, Vec<Vec3>)> {
        let mut all: Vec<(&'static str, Vec<Vec3>)> = self.chart.tubes.iter().map(|t| (t.0, t.4.iter().map(|&s| self.at(s)).collect())).collect();
        let (a, b, loops, _) = self.chart.coils;
        let mut coil = Vec::new();
        for i in 0..loops {
            let u = (i as f32 + 0.5) / loops as f32;
            let layer = ((i % 3) as f32 + 0.5) / 3.0;
            for k in [0.1, 0.5, 0.9] {
                let t = if i % 2 == 0 { k } else { 1.0 - k };
                coil.push(self.at([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * layer]));
            }
        }
        all.push(("small intestine", coil));
        all
    }

    /// How far along the animal a vertebra is.
    pub(crate) fn z(&self, v: f32) -> f32 {
        let ([ribs, loin], [a, b, c]) = (self.chart.count, self.marks);
        if v < ribs {
            a + (b - a) * (v - 1.0) / (ribs - 1.0)
        } else {
            b + (c - b) * (v - ribs) / loin
        }
    }

    pub(crate) fn vertebra(&self, z: f32) -> f32 {
        let ([ribs, loin], [a, b, c]) = (self.chart.count, self.marks);
        if z > b {
            1.0 + (z - a) / (b - a) * (ribs - 1.0)
        } else {
            ribs + (z - b) / (c - b) * loin
        }
    }

    /// Skin, muscle and ribs between the hollow and the outside.
    pub(crate) fn thick(&self, z: f32) -> f32 {
        let last = self.marks[1];
        let k = ((z - last) / (0.25 * self.plan.hip) + 1.0).clamp(0.0, 1.0);
        // A wall that is not swollen is thinner by what the swelling was.
        let swollen = if self.flesh.first().is_some_and(|f| f.flush) { 0.0 } else { 0.008 };
        let thick = (0.026 + 0.026 * k + swollen) * self.plan.hip;
        // A body drawn without its coat and fat has a thinner wall. How much is
        // a guess, held by the weight of the organs that must fit inside.
        let thick = if self.plan.skin.lean { 0.6 * thick } else { thick };
        // Without its coat, but never without its muscles.
        (thick - self.plan.skin.deep).max(0.5 * thick)
    }

    /// Floor and roof of the hollow at `z`, measured on the plan.
    fn measure_rise(&self, z: f32) -> [f32; 2] {
        use bone::{CHEST, LOIN, PELVIS};
        let b = &self.plan.bones;
        let id = if z > b[CHEST].head.z {
            CHEST
        } else if z > b[LOIN].head.z {
            LOIN
        } else {
            PELVIS
        };
        let Bone { head, tail, .. } = b[id];
        let t = ((z - head.z) / (tail.z - head.z)).clamp(0.0, 1.0);
        let h = self.plan.hip;
        let top = head.lerp(tail, t).y - 0.045 * h;
        let from = vec3(0.0, top - 0.02 * h, z);
        let floor = surface(&self.flesh, from, Vec3::NEG_Y).y + self.thick(z);
        [floor.min(top - 0.05 * h), top]
    }

    fn measure_wall(&self, z: f32, [low, top]: [f32; 2], high: f32) -> f32 {
        let from = vec3(0.0, low + (top - low) * high.clamp(0.02, 0.98), z);
        let x = surface(&self.flesh, from, Vec3::X).x - self.thick(z);
        x.max(0.02 * self.plan.hip)
    }

    /// Where `z` is in the table: the row, and how far to the next.
    fn row(&self, z: f32) -> (usize, f32) {
        let [from, to] = self.ends;
        let f = ((z - from) / (to - from)).clamp(0.0, 1.0) * (ROWS - 1) as f32;
        let i = (f as usize).min(ROWS - 2);
        (i, f - i as f32)
    }

    /// Floor and roof of the hollow at `z`.
    pub(crate) fn rise(&self, z: f32) -> [f32; 2] {
        let (i, t) = self.row(z);
        let (a, b) = (self.table[i].0, self.table[i + 1].0);
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    }

    /// Half the width of the hollow at `z`, at a height from 0 to 1.
    pub(crate) fn wall(&self, z: f32, high: f32) -> f32 {
        let (i, t) = self.row(z);
        let f = high.clamp(0.0, 1.0) * (COLUMNS - 1) as f32;
        let j = (f as usize).min(COLUMNS - 2);
        let at = |i: usize| {
            let r = &self.table[i].1;
            r[j] + (r[j + 1] - r[j]) * (f - j as f32)
        };
        at(i) + (at(i + 1) - at(i)) * t
    }

    pub(crate) fn at(&self, [v, x, y]: Spot) -> Vec3 {
        let z = self.z(v);
        let [low, top] = self.rise(z);
        vec3(x * self.wall(z, y), low + (top - low) * y, z)
    }

    /// How far back the diaphragm is at this side and height.
    pub(crate) fn dome(&self, x: f32, y: f32) -> f32 {
        let [cap, floor, side, roof] = self.chart.dome;
        let (x, y) = (x.clamp(-1.0, 1.0), (y * 2.0 - 1.0).clamp(-1.0, 1.0));
        let r = x.hypot(y).min(1.0);
        let end = if y < 0.0 { floor } else { roof };
        let k = if r > 1e-4 { (y / r).powi(2) } else { 0.0 };
        cap + (side + (end - side) * k - cap) * r.powf(2.4)
    }

    /// Press a point back inside its room.
    fn press(&self, p: Vec3, room: Room) -> Vec3 {
        let [low, top] = self.rise(p.z);
        // Squeezed near the wall, not cut off at it.
        let give = |x: f32, from: f32| {
            let over = (x.abs() - from).max(0.0) / (1.0 - from);
            x.signum() * (x.abs().min(from) + (1.0 - from) * over.tanh())
        };
        let y = 0.5 + 0.5 * give((p.y - low) / (top - low) * 2.0 - 1.0, 0.8);
        let wide = self.wall(p.z, y);
        let x = give(p.x / wide, 0.8);
        let v = self.vertebra(p.z);
        let edge = self.dome(x, y);
        let v = if room == Chest {
            v.min(edge)
        } else {
            v.max(edge)
        };
        vec3(x * wide, low + (top - low) * y, self.z(v))
    }
}

/// Bones and weights for something soft: the nearest of these, blended.
pub(crate) fn hang(bones: &[Bone], unit: f32, p: Vec3, on: &[usize]) -> ([u8; 4], [f32; 4]) {
    let mut near: Vec<(f32, usize)> = on
        .iter()
        .map(|&id| {
            let Bone { head, tail, .. } = bones[id];
            let ab = tail - head;
            let t = ((p - head).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
            (p.distance(head + ab * t), id)
        })
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = ([0u8; 4], [0.0f32; 4]);
    for (k, &(d, id)) in near.iter().take(4).enumerate() {
        out.0[k] = id as u8;
        out.1[k] = (-(d - near[0].0) / (0.035 * unit)).exp();
    }
    let sum: f32 = out.1.iter().sum();
    out.1 = out.1.map(|w| w / sum);
    out
}

/// What a closed skin holds.
pub(crate) fn volume(points: &[Vec3], faces: &[u32]) -> f32 {
    let six: f32 = faces
        .chunks(3)
        .map(|t| {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| points[i as usize]);
            a.dot(b.cross(c))
        })
        .sum();
    six.abs() / 6.0
}

/// A smooth line through some points, evenly walked.
pub(crate) fn smooth_line(points: &[Vec3], steps: usize) -> Vec<Vec3> {
    let last = points.len() - 1;
    let at = |j: usize| points[j.min(last)];
    let curve: Vec<Vec3> = (0..=steps)
        .map(|i| {
            let f = i as f32 / steps as f32 * last as f32;
            let k = (f as usize).min(last - 1);
            let t = f - k as f32;
            let (a, b, c, d) = (at(k.max(1) - 1), at(k), at(k + 1), at(k + 2));
            b + 0.5
                * t
                * (c - a + t * (2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a)))
        })
        .collect();
    curve
}

impl Innards {
    pub(crate) fn close(&mut self, name: &'static str, tissue: Tissue, from: usize) {
        let mut litres = 0.0;
        if !matches!(tissue, Artery | Vein | Nerve | Diaphragm | Airway | Gullet) {
            for t in self.body.indices[from..].chunks(3) {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| self.body.vertices[i as usize].pos);
                litres += a.dot(b.cross(c)) / 6.0;
            }
        }
        self.organs.push(Organ {
            name,
            tissue,
            indices: from..self.body.indices.len(),
            litres: litres.abs() * 1000.0,
        });
    }

    pub(crate) fn tube(
        &mut self,
        (bones, unit, seed): (&[Bone], f32, u64),
        path: &[Vec3],
        on: &[usize],
        tissue: Tissue,
        fine: f32,
        radius: impl Fn(f32) -> f32,
    ) {
        let last = path.len() - 1;
        let way =
            |i: usize| (path[(i + 1).min(last)] - path[i.saturating_sub(1)]).normalize_or(Vec3::Z);
        let mut sides = vec![way(0).any_orthonormal_vector()];
        for i in 1..=last {
            sides.push(lie(sides[i - 1], way(i)));
        }
        let round = if matches!(tissue, Gut | Colon) {
            14.0
        } else {
            8.0
        };
        let colour = tissue.colour();
        let hung: Vec<_> = path.iter().map(|&p| hang(bones, unit, p, on)).collect();
        Plan::sheet(
            &mut self.body,
            (round * fine) as usize + 5,
            last,
            false,
            |u, v| {
                let i = (v * last as f32).round() as usize;
                let (y, x) = (u * TAU).sin_cos();
                let n = sides[i] * x + way(i).cross(sides[i]) * y;
                // Closed at both ends.
                let end = if i == 0 || i == last { 0.05 } else { 1.0 };
                Vertex {
                    pos: path[i] + n * radius(v) * end,
                    normal: n,
                    colour: colour * (0.92 + 0.16 * dice(seed, i as u64)),
                    rough: 0.30,
                    hair: 0.0,
                    grain: way(i),
                    loose: 0.0,
                    bones: hung[i].0,
                    weights: hung[i].1,
                }
            },
        );
    }
}

impl Plan {
    fn chart(&self) -> &'static Chart {
        match self.sight {
            AnimalEye::Horse if self.name == "riding horse" => &RIDING_HORSE,
            AnimalEye::Horse | AnimalEye::Zebra | AnimalEye::Camel => &HORSE,
            AnimalEye::Deer | AnimalEye::Elk => &DEER,
            // The African ones have smooth kidneys.
            AnimalEye::Cow if matches!(self.name, "buffalo" | "wildebeest") => &BUFFALO,
            AnimalEye::Cow => &OX,
            AnimalEye::Boar => &BOAR,
            AnimalEye::Pig => &PIG,
            AnimalEye::Hippo => &HIPPO,
            AnimalEye::Elephant => &ELEPHANT,
            AnimalEye::Crocodile
            | AnimalEye::Alligator
            | AnimalEye::Komodo
            | AnimalEye::Axolotl
            | AnimalEye::Bullfrog
            | AnimalEye::Toad
            | AnimalEye::Tortoise => &CROC,
            AnimalEye::Bear => &BEAR,
            AnimalEye::Raccoon => &RACCOON,
            AnimalEye::Mouse if self.name == "brown rat" => &RAT,
            AnimalEye::Mouse => &MOUSE,
            AnimalEye::Squirrel => &SQUIRREL,
            AnimalEye::Hare => &HARE,
            AnimalEye::Lynx
            | AnimalEye::Puma
            | AnimalEye::Lion
            | AnimalEye::Lioness
            | AnimalEye::Tiger
            | AnimalEye::WhiteTiger
            | AnimalEye::Leopard
            | AnimalEye::Bobcat
            | AnimalEye::HouseCat
            | AnimalEye::CatBlue
            | AnimalEye::CatGreen
            | AnimalEye::CatCopper => &LYNX,
            _ => &HUNTER,
        }
    }

    /// The hollow of its trunk, at the size it was drawn.
    pub(crate) fn hollow(&self) -> Trunkful<'_> {
        Trunkful::new(self, self.chart())
    }

    /// Everything inside: organs, vessels and nerves. `cell` as in
    /// [`Plan::grow`].
    pub fn innards(&self, cell: f32) -> Innards {
        // Capture physical mass before returning to the drawing's coordinates.
        let cow = (self.name == "giraffe").then(|| giraffe::Thorax::new(self));
        self.innards_at(cell, cow)
    }

    fn innards_at(&self, cell: f32, cow: Option<giraffe::Thorax>) -> Innards {
        // At the size it was drawn, as the skin is.
        let k = self.skin.size;
        if k != 1.0 {
            let mut drawn = self.clone();
            drawn.scale(1.0 / k);
            drawn.skin.size = 1.0;
            let mut all = drawn.innards_at(cell / k, cow);
            all.body.scale(k);
            for o in &mut all.organs {
                o.litres *= k.powi(3);
            }
            return all;
        }
        let hollow = Trunkful::new(self, self.chart());
        let (chart, unit, h) = (hollow.chart, hollow.unit, self.hip);
        let trunk = [bone::PELVIS, bone::LOIN, bone::CHEST];
        let fine = (0.006 / cell).clamp(0.3, 1.0);
        let mut all = Innards::default();
        all.body.rest = self.bones.iter().map(|b| b.head).collect();

        let blobs = |mass: &Mass, grow: f32, k: f32| -> Vec<Flesh> {
            if let Some(cow) = cow {
                if mass.1 == Heart {
                    return cow.heart(&hollow, grow, k);
                }
            }
            let soft = 0.10 * unit;
            let one = |a, b, ra, rb| Flesh {
                bone: 0,
                a,
                b,
                ra,
                rb,
                wide: mass.3,
                soft,
                flush: false,
            };
            let ends: Vec<_> = mass
                .5
                .iter()
                .map(|&(a, b, ra, rb)| (hollow.at(a), hollow.at(b), ra, rb))
                .collect();
            let middle = ends.iter().map(|e| e.0 + e.1).sum::<Vec3>() / (2 * ends.len()) as f32;
            ends.into_iter()
                .flat_map(|(a, b, ra, rb)| {
                    let (a, b) = (middle + (a - middle) * k, middle + (b - middle) * k);
                    let (ra, rb) = (ra * unit * k + grow, rb * unit * k + grow);
                    if mass.1 != Kidney || !chart.grapes || grow > 0.0 {
                        return vec![one(a, b, ra, rb)];
                    }
                    // Many small kidneys on one stalk.
                    let mut all = vec![one(a, b, ra * 0.70, rb * 0.70)];
                    let (n, golden) = (54, PI * (3.0 - 5f32.sqrt()));
                    for i in 0..n {
                        let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
                        let (s, c) = (golden * i as f32).sin_cos();
                        let r = (1.0 - y * y).sqrt();
                        let d = vec3(r * c * mass.3, r * s, y) * ra * 0.80;
                        let at = a.lerp(b, 0.5 - 0.5 * y) + d;
                        all.push(Flesh {
                            soft: 0.05 * ra,
                            wide: 1.0,
                            ..one(at, at, 0.27 * ra, 0.27 * ra)
                        });
                    }
                    all
                })
                .collect()
        };
        let weight = |name: &str| {
            if let Some(volume) = cow.and_then(|c| c.volume(name)) {
                return Some(volume);
            }
            let share = chart.weights.iter().find(|w| w.0 == name)?.1;
            Some(share * 1e-3 * self.mass / 1050.0)
        };
        let mut sizes: Vec<(&str, f32)> = Vec::new();
        let size =
            |sizes: &[(&str, f32)], name| sizes.iter().find(|s| s.0 == name).map_or(1.0, |s| s.1);
        for mass in chart.masses {
            let mass = cow.map_or(mass, |c| c.lobes(mass));
            let &(name, tissue, room, _, others, _) = mass;
            let cut: Vec<Flesh> = chart
                .masses
                .iter()
                .filter(|m| others.contains(&m.0))
                .flat_map(|m| blobs(m, 0.02 * unit, size(&sizes, m.0)))
                .collect();
            let press = |p| {
                let q = hollow.press(p, room);
                match cow {
                    Some(cow) if tissue == Lung => cow.lung_base(&hollow, q, name == "left lung"),
                    _ => q,
                }
            };
            let fit_cell = match (cow, tissue) {
                (Some(_), Heart) => (cell * 2.).min(0.007),
                (Some(_), Lung) => (cell * 2.).min(0.012),
                _ => cell * 2.,
            };
            // Grown or shrunk to what this organ weighs.
            let mut k = 1.0;
            for _ in 0..if weight(name).is_some() { 4 } else { 0 } {
                let shape = blobs(mass, 0.0, k);
                let (points, faces) = Net::sample(&shape, &cut, fit_cell).skin();
                let points: Vec<Vec3> = points.into_iter().map(press).collect();
                let now = volume(&points, &faces).max(1e-9);
                k *= (weight(name).unwrap_or(now) / now).cbrt().clamp(0.6, 1.6);
            }
            sizes.push((name, k));
            let shape = blobs(mass, 0.0, k);
            let (points, indices) = Net::sample(&shape, &cut, cell * 1.3).skin();
            let (from, base) = (all.body.indices.len(), all.body.vertices.len() as u32);
            let colour = tissue.colour();
            for mut p in points {
                let n = steepest(p, |p| carved(&shape, &cut, p));
                p -= n * (carved(&shape, &cut, p) / n.length_squared().max(0.25));
                let mut q = press(p);
                if tissue == Lung && cow.is_none() {
                    // The two lungs never cross the middle.
                    let gap = 0.03 * unit;
                    q.x = if name.starts_with("left") {
                        q.x.max(gap)
                    } else {
                        q.x.min(-gap)
                    };
                }
                let (bones, weights) = hang(&self.bones, self.hip, q * vec3(0.0, 1.0, 1.0), &trunk);
                let mottle = crate::coat::noise(p * 30.0 / h, self.seed);
                all.body.vertices.push(Vertex {
                    pos: q,
                    normal: n.normalize_or(Vec3::Y),
                    colour: colour * (1.0 + 0.16 * mottle),
                    rough: 0.32,
                    hair: 0.0,
                    grain: Vec3::Y,
                    loose: 0.0,
                    bones,
                    weights,
                });
            }
            all.body.indices.extend(indices.iter().map(|i| i + base));
            all.close(name, tissue, from);
        }

        // The diaphragm, a sheet from wall to wall.
        let from = all.body.indices.len();
        let (nx, ny) = ((40.0 * fine) as usize, (16.0 * fine) as usize);
        Self::sheet(&mut all.body, nx, ny, false, |u, r| {
            let place = |u: f32, r: f32| {
                let (s, c) = (u * TAU).sin_cos();
                let (x, y) = (r * c, 0.5 + 0.5 * r * s);
                hollow.at([hollow.dome(x, y), x, y])
            };
            let pos = place(u, r);
            let du = place(u + 0.01, r) - place(u - 0.01, r);
            let dr = place(u, (r + 0.02).min(1.0)) - place(u, (r - 0.02).max(0.0));
            let (bones, weights) = hang(&self.bones, self.hip, pos * vec3(0.0, 1.0, 1.0), &trunk);
            // Its middle is tendon.
            let cord = 1.0 - ((r - 0.35) / 0.2).clamp(0.0, 1.0);
            Vertex {
                pos,
                normal: du.cross(dr).normalize_or(Vec3::Z),
                colour: Diaphragm.colour().lerp(vec3(0.62, 0.52, 0.42), cord),
                rough: 0.40,
                hair: 0.0,
                grain: Vec3::Y,
                loose: 0.0,
                bones,
                weights,
            }
        });
        all.close("diaphragm", Diaphragm, from);

        for &(name, tissue, radius, knobs, way) in chart.tubes {
            let from = all.body.indices.len();
            let points: Vec<Vec3> = way.iter().map(|&s| hollow.at(s)).collect();
            let path = smooth_line(&points, way.len() * (14.0 * fine) as usize);
            let n = path.len() as f32;
            all.tube(
                (&self.bones, self.hip, self.seed),
                &path,
                &trunk,
                tissue,
                fine,
                |v| radius * unit * (1.0 + knobs * (v * n * 0.9).sin()),
            );
            all.close(name, tissue, from);
        }
        // The small intestine hangs in loops, layer over layer.
        let (a, b, loops, radius) = chart.coils;
        let from = all.body.indices.len();
        let own = |k: u64| dice(self.seed + 51, k) - 0.5;
        let mut points = Vec::new();
        for i in 0..loops {
            let u = (i as f32 + 0.5) / loops as f32;
            for k in 0..7u64 {
                let t = k as f32 / 6.0;
                let t = if i % 2 == 0 { t } else { 1.0 - t };
                let id = i as u64 * 16 + k;
                let across = (t * 2.0 - 1.0) * (0.86 + 0.28 * own(id));
                let layer = ((i % 3) as f32 + 0.5) / 3.0;
                let wave = 0.17 * (k as f32 * 2.4 + i as f32 * 1.9).sin();
                let spot = [
                    a[0] + (b[0] - a[0]) * (u + 0.10 * own(id + 7000) + 0.05 * wave),
                    a[1] + (b[1] - a[1]) * (0.5 + 0.5 * across),
                    a[2] + (b[2] - a[2]) * (layer + wave).clamp(0.0, 1.0),
                ];
                points.push(hollow.at(spot));
            }
        }
        let path = smooth_line(&points, points.len() * (8.0 * fine) as usize);
        all.tube(
            (&self.bones, self.hip, self.seed),
            &path,
            &trunk,
            Gut,
            fine,
            |_| radius * unit,
        );
        all.close("small intestine", Gut, from);

        // Brain and tongue, in the head.
        let Bone { head, tail, .. } = self.bones[bone::HEAD];
        let (along, long) = ((tail - head).normalize(), head.distance(tail));
        let up = vec3(0.0, along.z, -along.y);
        let eye = (self.eyes[0] - head).dot(along) / long;
        let skull = self.on(bone::HEAD);
        let roof = |t: f32| {
            let p = head + along * t * long;
            surface(&skull, p, up)
        };
        // Two halves and a small brain take up about this much of a cube.
        let r = (weight("brain").unwrap_or(0.0) / 7.8).cbrt();
        let p = roof(eye * 0.42);
        let q = p + along * 0.9 * r;
        let lobe = |s: f32, a: Vec3, b: Vec3, ra: f32, rb: f32| Flesh {
            bone: bone::HEAD,
            a: a + Vec3::X * s * ra * 0.45,
            b: b + Vec3::X * s * rb * 0.40,
            ra,
            rb,
            wide: 0.85,
            soft: 0.05 * r,
            flush: false,
        };
        let deep = up * (r + 0.05 * long);
        let small = p - deep - along * 1.05 * r - up * 0.35 * r;
        let brain = [
            lobe(1.0, p - deep, q - deep, r, r * 0.74),
            lobe(-1.0, p - deep, q - deep, r, r * 0.74),
            lobe(0.0, small, small, r * 0.62, r * 0.62),
        ];
        let l = |t: f32, k: f32| {
            let mid = head + along * t * long;
            surface(&skull, mid, -up).lerp(roof(t), k)
        };
        let tongue = [
            lobe(
                0.0,
                l(eye * 0.8, 0.30),
                l(0.70, 0.34),
                0.060 * long,
                0.050 * long,
            ),
            lobe(
                0.0,
                l(0.70, 0.34),
                l(0.90, 0.36),
                0.050 * long,
                0.030 * long,
            ),
        ];
        let tongue = match crate::croc_body::who(self) {
            // Flat, and grown to the floor of the mouth all along.
            Some(who) => crate::croc_body::tongue(who),
            None => tongue,
        };
        for (name, tissue, shape) in [("brain", Brain, &brain[..]), ("tongue", Tongue, &tongue)] {
            let from = all.body.indices.len();
            let base = all.body.vertices.len() as u32;
            let (points, indices) = Net::sample(shape, &[], cell * 0.8).skin();
            for p in points {
                let n = steepest(p, |p| field(shape, p)).normalize_or(Vec3::Y);
                // Folds of the brain.
                let fold = crate::coat::noise(p * 9.0 / r, self.seed).abs();
                let fold = if tissue == Brain { fold } else { 0.5 };
                all.body.vertices.push(Vertex {
                    pos: p,
                    normal: n,
                    colour: tissue.colour() * (0.55 + 0.9 * fold).min(1.1),
                    rough: 0.30,
                    hair: 0.0,
                    grain: along,
                    loose: 0.0,
                    bones: [bone::HEAD as u8, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
            all.body.indices.extend(indices.iter().map(|i| i + base));
            all.close(name, tissue, from);
        }
        self.lines(&hollow, &mut all, fine, cow);
        all
    }

    /// Windpipe, gullet, vessels and nerves.
    fn lines(&self, hollow: &Trunkful, all: &mut Innards, fine: f32, cow: Option<giraffe::Thorax>) {
        // Counted for a dog, laid at the same places in this animal.
        let [ribs, loin] = hollow.chart.count;
        let own = |[v, x, y]: Spot| {
            let v = if v < 13.0 {
                1.0 + (v - 1.0) * (ribs - 1.0) / 12.0
            } else {
                ribs + (v - 13.0) * loin / 7.0
            };
            [v, x, y]
        };
        for &line in LINES {
            let (name, tissue, both, [ra, rb], way) = cow.map_or(line, |c| c.line(line));
            for side in 0..if both { 2 } else { 1 } {
                let s = if side == 0 { 1.0 } else { -1.0 };
                let mut on = vec![bone::CHEST];
                let points: Vec<Vec3> = way
                    .iter()
                    .map(|w| match *w {
                        In([v, x, y]) => {
                            for id in [bone::PELVIS, bone::LOIN] {
                                if !on.contains(&id) {
                                    on.push(id);
                                }
                            }
                            hollow.at(own([v, x * s, y]))
                        }
                        By(front, at, t, off) => {
                            let leg = &self.legs[side + if front { 0 } else { 2 }];
                            let id = match at {
                                Trunk(id) => id,
                                Blade => leg.blade.unwrap_or(bone::CHEST),
                                Upper => leg.upper,
                                Lower => leg.lower,
                                Cannon => leg.cannon,
                                Foot => leg.foot,
                            };
                            if !on.contains(&id) {
                                on.push(id);
                            }
                            let Bone { head, tail, .. } = self.bones[id];
                            let off = Vec3::from_array(off) * vec3(s, 1.0, 1.0) * self.hip;
                            let from = head.lerp(tail, t);
                            // Never out through the skin.
                            let skin = surface(&self.flesh, from, off.normalize_or(Vec3::Y));
                            from + off.clamp_length_max(0.80 * from.distance(skin))
                        }
                    })
                    .collect();
                let from = all.body.indices.len();
                let path = smooth_line(&points, points.len() * (9.0 * fine) as usize);
                // The windpipe is held open by rings.
                let n = path.len() as f32;
                let rings = if tissue == Airway { 0.07 } else { 0.0 };
                all.tube(
                    (&self.bones, self.hip, self.seed),
                    &path,
                    &on,
                    tissue,
                    fine,
                    |v| (ra + (rb - ra) * v) * self.hip * (1.0 + rings * (v * n * PI).cos()),
                );
                all.close(name, tissue, from);
            }
        }
    }
}
