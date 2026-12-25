// SPDX-License-Identifier: MPL-2.0
//! Species: the small set of numbers a whole tree grows from.
//!
//! A species is a growth recipe (crown envelope, how branches seek space and
//! light, how thick limbs get, leaf shape and spacing) plus its colours over
//! the year. A few seeded variants of each species become the archetypes the
//! renderer instances half a million times.

/// How the plant is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// Space-colonised hardwood crown.
    Broadleaf,
    /// Whorled conifer: one leader, tiers of side branches.
    Conifer,
    /// Rosette of fronds from the ground.
    Fern,
    /// Many stems from the ground, small crown.
    Shrub,
}

/// Crown envelope the attraction points fill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Crown {
    Ellipsoid,
    /// Wide, flat-topped (oak, old pine).
    Umbrella,
    /// Narrow and tall (birch).
    Ovoid,
    /// A flat dome with a level underside (stone pine).
    Parasol,
    /// A flame whose limbs climb beside the trunk (Italian cypress).
    Column,
}

/// Leaf outline, drawn exactly by a signed-distance formula in the shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum LeafShape {
    Oval = 0,
    OakLobed = 1,
    Palmate = 2,
    Birch = 3,
    SpruceShoot = 4,
    PineTuft = 5,
    FernFrond = 6,
    Hazel = 7,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Species {
    pub name: &'static str,
    pub form: Form,
    pub crown: Crown,
    /// Mature height range in metres.
    pub height: (f32, f32),
    /// Crown base as a fraction of height.
    pub crown_base: f32,
    /// Crown radius as a fraction of height.
    pub crown_radius: f32,
    /// Attraction points in the crown (broadleaf trees only).
    pub points: usize,
    /// Growth step (m).
    pub step: f32,
    /// Upward pull (positive) when choosing growth direction.
    pub tropism: f32,
    /// Droop of outer twigs (birch weeping).
    pub droop: f32,
    /// Pipe-model exponent (2 = area preserving, up to 3).
    pub pipe: f32,
    /// Twig radius (m).
    pub twig: f32,
    pub leaf: LeafShape,
    /// Leaf length (m) and width / length.
    pub leaf_len: f32,
    pub leaf_aspect: f32,
    /// Leaves per metre of twig.
    pub leaf_density: f32,
    pub evergreen: bool,
    /// Linear RGB.
    pub bark: [f32; 3],
    pub leaf_spring: [f32; 3],
    pub leaf_summer: [f32; 3],
    pub leaf_autumn: [f32; 3],
    /// Bark pattern id for the shader (0 furrowed, 1 smooth, 2 birch,
    /// 3 plates, 4 fibrous ridges).
    pub bark_pattern: u32,
    /// Trunk thickness relative to the usual for its height (redwood ~2).
    pub girth: f32,
    /// How far up its height the trunk goes on as one stem before the crown
    /// divides it: high in birch, low in oak. Conifers always keep theirs.
    pub leader: f32,
}

pub const OAK: Species = Species {
    name: "oak",
    form: Form::Broadleaf,
    crown: Crown::Umbrella,
    height: (18.0, 26.0),
    crown_base: 0.28,
    crown_radius: 0.42,
    points: 2600,
    step: 0.32,
    tropism: 0.05,
    droop: 0.04,
    pipe: 2.35,
    twig: 0.006,
    leaf: LeafShape::OakLobed,
    leaf_len: 0.15,
    leaf_aspect: 0.62,
    leaf_density: 22.0,
    evergreen: false,
    bark: [0.21, 0.18, 0.15],
    leaf_spring: [0.20, 0.36, 0.06],
    leaf_summer: [0.055, 0.13, 0.03],
    leaf_autumn: [0.38, 0.20, 0.05],
    bark_pattern: 0,
    girth: 1.0,
    leader: 0.42,
};

pub const BEECH: Species = Species {
    name: "beech",
    form: Form::Broadleaf,
    crown: Crown::Ellipsoid,
    height: (22.0, 32.0),
    crown_base: 0.35,
    crown_radius: 0.30,
    points: 2400,
    step: 0.34,
    tropism: 0.12,
    droop: 0.02,
    pipe: 2.4,
    twig: 0.005,
    leaf: LeafShape::Oval,
    leaf_len: 0.12,
    leaf_aspect: 0.6,
    leaf_density: 27.0,
    evergreen: false,
    bark: [0.30, 0.30, 0.28],
    leaf_spring: [0.26, 0.46, 0.07],
    leaf_summer: [0.07, 0.17, 0.035],
    leaf_autumn: [0.48, 0.22, 0.04],
    bark_pattern: 1,
    girth: 1.0,
    leader: 0.62,
};

pub const BIRCH: Species = Species {
    name: "birch",
    form: Form::Broadleaf,
    crown: Crown::Ovoid,
    height: (15.0, 22.0),
    crown_base: 0.30,
    crown_radius: 0.20,
    points: 1700,
    step: 0.28,
    tropism: 0.18,
    droop: 0.22,
    pipe: 2.2,
    twig: 0.004,
    leaf: LeafShape::Birch,
    leaf_len: 0.08,
    leaf_aspect: 0.72,
    leaf_density: 38.0,
    evergreen: false,
    bark: [0.50, 0.49, 0.46],
    leaf_spring: [0.30, 0.50, 0.08],
    leaf_summer: [0.10, 0.22, 0.04],
    leaf_autumn: [0.62, 0.45, 0.05],
    bark_pattern: 2,
    girth: 1.0,
    leader: 0.88,
};

pub const MAPLE: Species = Species {
    name: "maple",
    form: Form::Broadleaf,
    crown: Crown::Ellipsoid,
    height: (16.0, 24.0),
    crown_base: 0.30,
    crown_radius: 0.36,
    points: 2200,
    step: 0.32,
    tropism: 0.08,
    droop: 0.03,
    pipe: 2.3,
    twig: 0.006,
    leaf: LeafShape::Palmate,
    leaf_len: 0.17,
    leaf_aspect: 1.0,
    leaf_density: 19.0,
    evergreen: false,
    bark: [0.22, 0.19, 0.16],
    leaf_spring: [0.24, 0.42, 0.07],
    leaf_summer: [0.06, 0.15, 0.035],
    leaf_autumn: [0.62, 0.07, 0.03],
    bark_pattern: 0,
    girth: 1.0,
    leader: 0.55,
};

pub const SPRUCE: Species = Species {
    name: "spruce",
    form: Form::Conifer,
    crown: Crown::Ellipsoid,
    height: (24.0, 36.0),
    crown_base: 0.08,
    crown_radius: 0.17,
    points: 0,
    step: 0.3,
    tropism: 0.0,
    droop: 0.35,
    pipe: 2.3,
    twig: 0.005,
    leaf: LeafShape::SpruceShoot,
    leaf_len: 0.16,
    leaf_aspect: 0.5,
    leaf_density: 15.0,
    evergreen: true,
    bark: [0.17, 0.11, 0.08],
    leaf_spring: [0.05, 0.13, 0.05],
    leaf_summer: [0.03, 0.085, 0.035],
    leaf_autumn: [0.03, 0.075, 0.032],
    bark_pattern: 3,
    girth: 1.0,
    leader: 1.0,
};

pub const PINE: Species = Species {
    name: "pine",
    form: Form::Conifer,
    crown: Crown::Umbrella,
    height: (20.0, 30.0),
    crown_base: 0.55,
    crown_radius: 0.18,
    points: 0,
    step: 0.3,
    tropism: 0.3,
    droop: 0.05,
    pipe: 2.3,
    twig: 0.006,
    leaf: LeafShape::PineTuft,
    leaf_len: 0.2,
    leaf_aspect: 0.9,
    leaf_density: 9.0,
    evergreen: true,
    bark: [0.33, 0.17, 0.09],
    leaf_spring: [0.09, 0.18, 0.05],
    leaf_summer: [0.06, 0.13, 0.04],
    leaf_autumn: [0.06, 0.12, 0.04],
    bark_pattern: 3,
    girth: 1.0,
    leader: 1.0,
};

pub const FIR: Species = Species {
    name: "fir",
    form: Form::Conifer,
    crown: Crown::Ellipsoid,
    height: (22.0, 38.0),
    crown_base: 0.05,
    crown_radius: 0.15,
    points: 0,
    step: 0.3,
    tropism: 0.0,
    droop: 0.08,
    pipe: 2.3,
    twig: 0.005,
    leaf: LeafShape::SpruceShoot,
    leaf_len: 0.14,
    leaf_aspect: 0.62,
    leaf_density: 17.0,
    evergreen: true,
    bark: [0.22, 0.21, 0.20],
    leaf_spring: [0.05, 0.12, 0.07],
    leaf_summer: [0.025, 0.07, 0.045],
    leaf_autumn: [0.025, 0.065, 0.042],
    bark_pattern: 1,
    girth: 0.95,
    leader: 1.0,
};

pub const DOUGLAS: Species = Species {
    name: "douglas fir",
    form: Form::Conifer,
    crown: Crown::Ellipsoid,
    height: (34.0, 55.0),
    crown_base: 0.32,
    crown_radius: 0.15,
    points: 0,
    step: 0.3,
    tropism: 0.0,
    droop: 0.4,
    pipe: 2.3,
    twig: 0.005,
    leaf: LeafShape::SpruceShoot,
    leaf_len: 0.22,
    leaf_aspect: 0.6,
    leaf_density: 17.0,
    evergreen: true,
    bark: [0.20, 0.12, 0.08],
    leaf_spring: [0.08, 0.17, 0.06],
    leaf_summer: [0.04, 0.10, 0.04],
    leaf_autumn: [0.04, 0.095, 0.038],
    bark_pattern: 3,
    girth: 1.25,
    leader: 1.0,
};

pub const REDWOOD: Species = Species {
    name: "redwood",
    form: Form::Conifer,
    crown: Crown::Ovoid,
    height: (48.0, 72.0),
    crown_base: 0.42,
    crown_radius: 0.085,
    points: 0,
    step: 0.3,
    tropism: 0.0,
    droop: 0.35,
    pipe: 2.3,
    twig: 0.005,
    leaf: LeafShape::SpruceShoot,
    leaf_len: 0.22,
    leaf_aspect: 0.75,
    leaf_density: 18.0,
    evergreen: true,
    bark: [0.30, 0.14, 0.08],
    leaf_spring: [0.07, 0.15, 0.05],
    leaf_summer: [0.04, 0.095, 0.035],
    leaf_autumn: [0.04, 0.09, 0.035],
    bark_pattern: 4,
    girth: 2.1,
    leader: 1.0,
};

pub const FERN: Species = Species {
    name: "fern",
    form: Form::Fern,
    crown: Crown::Ellipsoid,
    height: (0.7, 1.2),
    crown_base: 0.0,
    crown_radius: 0.8,
    points: 0,
    step: 0.1,
    tropism: 0.0,
    droop: 0.4,
    pipe: 2.0,
    twig: 0.003,
    leaf: LeafShape::FernFrond,
    leaf_len: 0.9,
    leaf_aspect: 0.32,
    leaf_density: 0.0,
    evergreen: false,
    bark: [0.10, 0.12, 0.05],
    leaf_spring: [0.18, 0.40, 0.06],
    leaf_summer: [0.08, 0.20, 0.035],
    leaf_autumn: [0.36, 0.20, 0.06],
    bark_pattern: 1,
    girth: 1.0,
    leader: 0.0,
};

pub const HAZEL: Species = Species {
    name: "hazel",
    form: Form::Shrub,
    crown: Crown::Ellipsoid,
    height: (2.4, 4.2),
    crown_base: 0.22,
    crown_radius: 0.42,
    points: 0,
    step: 0.12,
    tropism: 0.15,
    droop: 0.1,
    pipe: 2.2,
    twig: 0.004,
    leaf: LeafShape::Hazel,
    leaf_len: 0.09,
    leaf_aspect: 0.85,
    leaf_density: 13.0,
    evergreen: false,
    bark: [0.24, 0.18, 0.13],
    leaf_spring: [0.24, 0.44, 0.08],
    leaf_summer: [0.08, 0.19, 0.04],
    leaf_autumn: [0.45, 0.36, 0.06],
    bark_pattern: 1,
    girth: 0.6,
    leader: 0.0,
};

/// Italian stone pine: 12 to 20 m, a broad flat crown on a bare trunk, needles of 10 to 20 cm,
/// red-brown bark in plates.
pub const STONE_PINE: Species = Species {
    name: "stone pine",
    form: Form::Broadleaf,
    crown: Crown::Parasol,
    height: (13.0, 17.0),
    crown_base: 0.68,
    crown_radius: 0.40,
    points: 2600,
    step: 0.34,
    tropism: 0.10,
    droop: 0.0,
    pipe: 2.35,
    twig: 0.007,
    leaf: LeafShape::PineTuft,
    leaf_len: 0.17,
    leaf_aspect: 0.9,
    leaf_density: 9.0,
    evergreen: true,
    bark: [0.31, 0.165, 0.095],
    leaf_spring: [0.09, 0.17, 0.045],
    leaf_summer: [0.055, 0.115, 0.032],
    leaf_autumn: [0.055, 0.11, 0.032],
    bark_pattern: 3,
    girth: 0.85,
    leader: 0.5,
};

/// Italian cypress, the slender kind (var. sempervirens): dark green scale leaves on fine sprays,
/// thin grey-brown bark. Wild trees reach 20 to 30 m, planted ones are mostly lower.
pub const CYPRESS: Species = Species {
    name: "cypress",
    form: Form::Conifer,
    crown: Crown::Column,
    height: (14.0, 20.0),
    crown_base: 0.05,
    crown_radius: 0.072,
    points: 0,
    step: 0.3,
    tropism: 0.0,
    droop: 0.0,
    pipe: 2.3,
    twig: 0.004,
    leaf: LeafShape::SpruceShoot,
    leaf_len: 0.15,
    leaf_aspect: 0.42,
    leaf_density: 22.0,
    evergreen: true,
    bark: [0.22, 0.185, 0.15],
    leaf_spring: [0.045, 0.095, 0.03],
    leaf_summer: [0.026, 0.062, 0.022],
    leaf_autumn: [0.026, 0.058, 0.022],
    bark_pattern: 0,
    girth: 0.9,
    leader: 1.0,
};

/// Olive: 4.5 to 9 m, much branched, narrow leaves of 4 to 7.5 cm by 0.8 to 1.9 cm, grey-green
/// above and silvery beneath.
pub const OLIVE: Species = Species {
    name: "olive",
    form: Form::Broadleaf,
    crown: Crown::Ellipsoid,
    height: (5.0, 7.5),
    crown_base: 0.24,
    crown_radius: 0.44,
    points: 2600,
    step: 0.55,
    tropism: 0.02,
    droop: 0.10,
    pipe: 2.4,
    twig: 0.0035,
    leaf: LeafShape::Oval,
    leaf_len: 0.064,
    leaf_aspect: 0.24,
    leaf_density: 150.0,
    evergreen: true,
    bark: [0.27, 0.25, 0.22],
    leaf_spring: [0.16, 0.21, 0.10],
    leaf_summer: [0.105, 0.14, 0.078],
    leaf_autumn: [0.105, 0.14, 0.078],
    bark_pattern: 0,
    girth: 1.6,
    leader: 0.24,
};

/// Bougainvillea grown as a free bush: blades of 5 to 13 by 3 to 6 cm (Flora of China).
pub const BOUGAINVILLEA: Species = Species {
    name: "bougainvillea",
    height: (2.2, 3.4),
    crown_base: 0.10,
    crown_radius: 0.55,
    droop: 0.3,
    leaf: LeafShape::Oval,
    leaf_len: 0.085,
    leaf_aspect: 0.52,
    leaf_density: 15.0,
    evergreen: true,
    bark: [0.27, 0.23, 0.18],
    leaf_spring: [0.12, 0.24, 0.05],
    leaf_summer: [0.055, 0.135, 0.030],
    leaf_autumn: [0.055, 0.135, 0.030],
    girth: 0.8,
    ..HAZEL
};

/// Chinese hibiscus: 1.2 to 3 m, toothed leaves of 8 to 15 cm (NC State Extension).
pub const HIBISCUS: Species = Species {
    name: "hibiscus",
    height: (1.6, 2.8),
    crown_base: 0.12,
    crown_radius: 0.46,
    leaf: LeafShape::Birch,
    leaf_len: 0.105,
    leaf_aspect: 0.62,
    leaf_density: 17.0,
    evergreen: true,
    bark: [0.29, 0.26, 0.21],
    leaf_spring: [0.09, 0.21, 0.04],
    leaf_summer: [0.036, 0.110, 0.024],
    leaf_autumn: [0.036, 0.110, 0.024],
    girth: 0.7,
    ..HAZEL
};

/// Mastic, the round bush of Mediterranean coasts: 1 to 3 m, evergreen leaves of 8 to 12 leaflets
/// (University of Oldenburg). The length of a whole leaf, 7 cm, is a guess.
pub const MASTIC: Species = Species {
    name: "mastic",
    height: (1.3, 2.4),
    crown_base: 0.05,
    crown_radius: 0.62,
    leaf: LeafShape::SpruceShoot,
    leaf_len: 0.070,
    leaf_aspect: 0.62,
    leaf_density: 34.0,
    evergreen: true,
    bark: [0.21, 0.18, 0.15],
    leaf_spring: [0.12, 0.19, 0.05],
    leaf_summer: [0.045, 0.100, 0.028],
    leaf_autumn: [0.045, 0.100, 0.028],
    girth: 0.8,
    ..HAZEL
};

/// Every species of the forest, in id order. Trees first, then the understory.
pub const ALL: [Species; 11] = [
    OAK, BEECH, BIRCH, MAPLE, SPRUCE, PINE, FIR, DOUGLAS, REDWOOD, FERN, HAZEL,
];
/// Index of the first understory species in [`ALL`].
pub const FIRST_UNDERSTORY: usize = 9;
/// Seeded variants grown per species, the young ones included.
pub const VARIANTS: [usize; 11] = [6, 6, 6, 6, 4, 4, 3, 3, 3, 3, 3];
/// How many of them are young trees; these come last.
pub const YOUNG: [usize; 11] = [2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0];

/// The species as it grows in its first decades: a slim crown from low down on a leader that is
/// still the tallest shoot. A grown tree made small is a ball on a bare stick instead.
#[must_use]
pub fn young(sp: &Species) -> Species {
    Species {
        crown: Crown::Ovoid,
        height: (8.0, 11.0),
        crown_base: 0.10,
        crown_radius: sp.crown_radius.min(0.34) * 0.8,
        points: sp.points / 4,
        leaf_density: sp.leaf_density * 0.7,
        leader: 0.88,
        ..*sp
    }
}
