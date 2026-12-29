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
    leaf_autumn: [0.54, 0.25, 0.04],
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
    leaf_autumn: [0.64, 0.30, 0.035],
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
    leaf_autumn: [0.76, 0.56, 0.045],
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
    leaf_autumn: [0.80, 0.09, 0.025],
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
    crown_radius: 0.22,
    points: 0,
    step: 0.3,
    tropism: 0.0,
    droop: 0.26,
    pipe: 2.3,
    twig: 0.005,
    leaf: LeafShape::SpruceShoot,
    leaf_len: 0.24,
    leaf_aspect: 0.65,
    leaf_density: 24.0,
    evergreen: true,
    bark: [0.15, 0.10, 0.075],
    leaf_spring: [0.07, 0.16, 0.055],
    leaf_summer: [0.042, 0.115, 0.042],
    leaf_autumn: [0.040, 0.105, 0.040],
    bark_pattern: 3,
    girth: 1.0,
    leader: 1.0,
};

pub const PINE: Species = Species {
    name: "pine",
    form: Form::Conifer,
    crown: Crown::Umbrella,
    height: (20.0, 30.0),
    crown_base: 0.48,
    crown_radius: 0.26,
    points: 0,
    step: 0.3,
    tropism: 0.3,
    droop: 0.05,
    pipe: 2.3,
    twig: 0.006,
    leaf: LeafShape::PineTuft,
    leaf_len: 0.28,
    leaf_aspect: 1.0,
    leaf_density: 16.0,
    evergreen: true,
    bark: [0.28, 0.145, 0.08],
    leaf_spring: [0.095, 0.19, 0.055],
    leaf_summer: [0.065, 0.145, 0.045],
    leaf_autumn: [0.062, 0.135, 0.042],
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
    crown_radius: 0.20,
    points: 0,
    step: 0.3,
    tropism: 0.0,
    droop: 0.12,
    pipe: 2.3,
    twig: 0.005,
    leaf: LeafShape::SpruceShoot,
    leaf_len: 0.22,
    leaf_aspect: 0.72,
    leaf_density: 26.0,
    evergreen: true,
    bark: [0.20, 0.19, 0.18],
    leaf_spring: [0.065, 0.15, 0.08],
    leaf_summer: [0.038, 0.105, 0.058],
    leaf_autumn: [0.036, 0.098, 0.054],
    bark_pattern: 1,
    girth: 0.95,
    leader: 1.0,
};

pub const DOUGLAS: Species = Species {
    name: "douglas fir",
    form: Form::Conifer,
    crown: Crown::Ellipsoid,
    height: (34.0, 55.0),
    crown_base: 0.26,
    crown_radius: 0.20,
    points: 0,
    step: 0.3,
    tropism: 0.0,
    droop: 0.28,
    pipe: 2.3,
    twig: 0.005,
    leaf: LeafShape::SpruceShoot,
    leaf_len: 0.28,
    leaf_aspect: 0.70,
    leaf_density: 25.0,
    evergreen: true,
    bark: [0.18, 0.11, 0.075],
    leaf_spring: [0.085, 0.185, 0.062],
    leaf_summer: [0.048, 0.125, 0.046],
    leaf_autumn: [0.045, 0.118, 0.044],
    bark_pattern: 3,
    girth: 1.25,
    leader: 1.0,
};

pub const REDWOOD: Species = Species {
    name: "redwood",
    form: Form::Conifer,
    crown: Crown::Ovoid,
    height: (48.0, 72.0),
    crown_base: 0.34,
    crown_radius: 0.135,
    points: 0,
    step: 0.3,
    tropism: 0.0,
    droop: 0.24,
    pipe: 2.3,
    twig: 0.005,
    leaf: LeafShape::SpruceShoot,
    leaf_len: 0.30,
    leaf_aspect: 0.85,
    leaf_density: 28.0,
    evergreen: true,
    bark: [0.24, 0.115, 0.065],
    leaf_spring: [0.082, 0.175, 0.055],
    leaf_summer: [0.052, 0.128, 0.044],
    leaf_autumn: [0.050, 0.120, 0.042],
    bark_pattern: 4,
    girth: 1.75,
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

#[inline]
fn srgb_u8_to_linear(c: u8) -> f32 {
    let s = f32::from(c) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn srgb_rgb_to_linear(rgb: [u8; 3]) -> [f32; 3] {
    [
        srgb_u8_to_linear(rgb[0]),
        srgb_u8_to_linear(rgb[1]),
        srgb_u8_to_linear(rgb[2]),
    ]
}

#[inline]
fn contains_any_icase(haystack: &str, needles: &[&str]) -> bool {
    let h = haystack.as_bytes();
    needles.iter().any(|needle| {
        let n = needle.as_bytes();
        n.len() <= h.len() && h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
    })
}

impl Species {
    /// Convert a [`foreplay_core::arbor_catalog::SpeciesDnaView`] (plus optional
    /// [`foreplay_core::arbor_catalog::PhenologyDna`] calendar) from the embedded
    /// 2,237-species botanical catalog into a growable Flora [`Species`] recipe.
    #[must_use]
    pub fn from_catalog_dna(
        view: &foreplay_core::arbor_catalog::SpeciesDnaView<'_>,
        pheno: Option<&foreplay_core::arbor_catalog::PhenologyDna>,
    ) -> Self {
        use foreplay_core::arbor_catalog::SpeciesCategory;

        let dna = view.dna;
        let common = view.common_name;
        let latin = view.latin_name;

        let is_conifer = view.has_tag("conifer")
            || view.has_tag("needle-leaf")
            || view.has_tag("pine-leaf")
            || view.has_tag("scale-leaf")
            || contains_any_icase(
                common,
                &[
                    "pine", "spruce", "fir", "redwood", "cedar", "cypress", "hemlock", "larch",
                    "juniper", "yew", "sequoia",
                ],
            )
            || contains_any_icase(
                latin,
                &[
                    "pinus", "picea", "abies", "sequoia", "tsuga", "larix", "cedrus", "cupressus",
                ],
            );

        let form = match view.category {
            SpeciesCategory::Fern => Form::Fern,
            SpeciesCategory::Tree => {
                if is_conifer {
                    Form::Conifer
                } else if contains_any_icase(common, &["tree fern"]) {
                    Form::Fern
                } else {
                    Form::Broadleaf
                }
            }
            SpeciesCategory::Shrub => Form::Shrub,
            _ => {
                if view.has_tag("fern")
                    || view.has_tag("fern-leaf")
                    || view.has_tag("frond-leaf")
                {
                    Form::Fern
                } else if is_conifer && dna.height_m >= 3.0 {
                    Form::Conifer
                } else if dna.is_tree() && dna.height_m >= 4.0 {
                    Form::Broadleaf
                } else {
                    Form::Shrub
                }
            }
        };

        let is_pine = view.has_tag("pine-leaf")
            || contains_any_icase(common, &["pine"])
            || contains_any_icase(latin, &["pinus"]);

        let leaf = match form {
            Form::Fern => LeafShape::FernFrond,
            Form::Conifer => {
                if is_pine {
                    LeafShape::PineTuft
                } else {
                    LeafShape::SpruceShoot
                }
            }
            Form::Broadleaf | Form::Shrub => {
                if view.has_tag("oak-leaf")
                    || view.has_tag("lobed")
                    || contains_any_icase(common, &["oak"])
                    || contains_any_icase(latin, &["quercus"])
                {
                    LeafShape::OakLobed
                } else if view.has_tag("maple-leaf")
                    || view.has_tag("palmate-leaf")
                    || view.has_tag("palmate")
                    || contains_any_icase(common, &["maple", "sycamore", "sweetgum"])
                    || contains_any_icase(latin, &["acer", "platanus"])
                {
                    LeafShape::Palmate
                } else if contains_any_icase(common, &["birch", "alder", "aspen", "poplar"])
                    || contains_any_icase(latin, &["betula", "alnus", "populus"])
                {
                    LeafShape::Birch
                } else if form == Form::Shrub
                    || view.has_tag("round-leaf")
                    || contains_any_icase(common, &["hazel"])
                    || contains_any_icase(latin, &["corylus"])
                {
                    LeafShape::Hazel
                } else {
                    LeafShape::Oval
                }
            }
        };

        let bark_pattern = match view.bark_type_name {
            "furrowed" | "ironbark" | "diamond" | "block" | "reticulate" | "cork" => 0,
            "smooth" | "lenticel" | "satin" | "spotted" | "mottled" | "fine" | "none"
            | "rainbow" | "ringed" => 1,
            "paper" | "scroll" | "ribbon" | "scribbly" | "lace" => 2,
            "plate" | "scaly" | "box" => 3,
            "fibrous" | "shaggy" | "stringybark" => 4,
            _ => 0,
        };

        let crown = match form {
            Form::Conifer => {
                if leaf == LeafShape::PineTuft || view.has_tag("spreading") || dna.spread >= 0.42 {
                    Crown::Umbrella
                } else if (dna.spread <= 0.15 && dna.lift >= 0.70)
                    || contains_any_icase(common, &["cypress"])
                {
                    Crown::Column
                } else if bark_pattern == 4
                    || contains_any_icase(common, &["redwood", "sequoia"])
                {
                    Crown::Ovoid
                } else {
                    Crown::Ellipsoid
                }
            }
            Form::Broadleaf => {
                if dna.spread >= 0.54 || leaf == LeafShape::OakLobed {
                    Crown::Umbrella
                } else if dna.spread <= 0.30 || leaf == LeafShape::Birch {
                    Crown::Ovoid
                } else {
                    Crown::Ellipsoid
                }
            }
            Form::Shrub | Form::Fern => Crown::Ellipsoid,
        };

        let evergreen = if view.has_tag("evergreen") {
            true
        } else if view.has_tag("deciduous") {
            false
        } else if let Some(ph) = pheno {
            ph.days[10] >= 511
        } else {
            form == Form::Conifer
                && !contains_any_icase(common, &["larch", "dawn redwood", "bald cypress"])
        };

        let h = match form {
            Form::Broadleaf | Form::Conifer => dna.height_m.clamp(3.0, 75.0),
            Form::Shrub => dna.height_m.clamp(0.6, 8.0),
            Form::Fern => dna.height_m.clamp(0.4, 3.0),
        };
        let height = (h * 0.85, h * 1.15);

        let crown_base = match form {
            Form::Fern => 0.0,
            Form::Conifer => dna.start.clamp(0.05, 0.58),
            Form::Broadleaf => dna.start.clamp(0.18, 0.55),
            Form::Shrub => dna.start.clamp(0.08, 0.30),
        };
        let crown_radius = match form {
            Form::Fern => 0.8,
            Form::Conifer => (dna.spread * 0.65).clamp(0.08, 0.28),
            Form::Broadleaf => (dna.spread * 0.68).clamp(0.18, 0.48),
            Form::Shrub => (dna.spread * 0.72).clamp(0.32, 0.65),
        };

        let leaf_len = match form {
            Form::Fern => (h * 0.85).clamp(0.35, 1.4),
            Form::Conifer => dna.leaf_size_m.clamp(0.16, 0.32),
            Form::Broadleaf => (dna.leaf_size_m * 0.75).clamp(0.06, 0.24),
            Form::Shrub => (dna.leaf_size_m * 0.45).clamp(0.05, 0.16),
        };
        let leaf_aspect = match leaf {
            LeafShape::Palmate => 1.0,
            LeafShape::PineTuft => 0.95,
            LeafShape::Hazel => 0.85,
            LeafShape::Birch => 0.72,
            LeafShape::SpruceShoot => 0.70,
            LeafShape::OakLobed => 0.62,
            LeafShape::Oval => {
                if view.has_tag("lance-leaf") {
                    0.32
                } else {
                    0.60
                }
            }
            LeafShape::FernFrond => 0.32,
        };

        let dens = dna.density.clamp(0.5, 1.8);
        let leaf_density = match form {
            Form::Fern => 0.0,
            Form::Conifer => {
                if leaf == LeafShape::PineTuft {
                    (15.0 * dens).clamp(12.0, 24.0)
                } else {
                    (22.0 * dens).clamp(16.0, 32.0)
                }
            }
            Form::Shrub => (14.0 * dens).clamp(10.0, 28.0),
            Form::Broadleaf => {
                (22.0 * dens * (0.14 / leaf_len.max(0.06)).sqrt()).clamp(14.0, 48.0)
            }
        };

        let droop = match form {
            Form::Conifer => (dna.droop * 0.65).clamp(0.0, 0.35),
            Form::Broadleaf => (dna.droop * 0.45).clamp(0.02, 0.42),
            Form::Shrub => (dna.droop * 0.5).clamp(0.05, 0.35),
            Form::Fern => 0.4,
        };
        let tropism = match form {
            Form::Broadleaf => (dna.lift * 0.28 - 0.04).clamp(0.02, 0.24),
            Form::Conifer => {
                if leaf == LeafShape::PineTuft {
                    0.25
                } else {
                    0.0
                }
            }
            Form::Shrub => 0.15,
            Form::Fern => 0.0,
        };

        let leaf_summer = srgb_rgb_to_linear(dna.leaf_rgb);
        let tips_lin = srgb_rgb_to_linear(dna.tips_rgb);
        let bark = srgb_rgb_to_linear(dna.bark_rgb);
        let leaf_spring = [
            (leaf_summer[0] * 1.45 * 0.55 + tips_lin[0] * 0.45).clamp(0.01, 0.95),
            (leaf_summer[1] * 1.45 * 0.55 + tips_lin[1] * 0.45).clamp(0.01, 0.95),
            (leaf_summer[2] * 1.30 * 0.55 + tips_lin[2] * 0.45).clamp(0.01, 0.95),
        ];
        let leaf_autumn = if let Some(ph) = pheno.filter(|p| p.fall_rgb != [0, 0, 0]) {
            srgb_rgb_to_linear(ph.fall_rgb)
        } else if evergreen {
            [
                (leaf_summer[0] * 0.95).clamp(0.0, 1.0),
                (leaf_summer[1] * 0.92).clamp(0.0, 1.0),
                (leaf_summer[2] * 0.95).clamp(0.0, 1.0),
            ]
        } else if leaf_summer[0] > leaf_summer[1] {
            [0.72, 0.14, 0.03]
        } else {
            [0.58, 0.32, 0.045]
        };

        let girth = match form {
            Form::Broadleaf | Form::Conifer => {
                (dna.radius_m / (h * 0.017).max(0.05)).clamp(0.65, 2.0)
            }
            Form::Shrub => 0.65,
            Form::Fern => 1.0,
        };
        let leader = match form {
            Form::Conifer => 1.0,
            Form::Broadleaf => (0.35 + (1.0 - dna.spread) * 0.65).clamp(0.35, 0.90),
            Form::Shrub | Form::Fern => 0.0,
        };
        let points = match form {
            Form::Broadleaf => ((1400.0 + h * 50.0) as usize).clamp(1200, 2600),
            Form::Conifer | Form::Shrub | Form::Fern => 0,
        };
        let step = match form {
            Form::Broadleaf => 0.32,
            Form::Conifer => 0.30,
            Form::Shrub => (h * 0.04).clamp(0.05, 0.14),
            Form::Fern => 0.10,
        };
        let pipe = match form {
            Form::Fern => 2.0,
            Form::Shrub => 2.2,
            Form::Broadleaf | Form::Conifer => 2.3,
        };
        let twig = match form {
            Form::Fern => 0.003,
            Form::Shrub => 0.004,
            Form::Conifer => 0.005,
            Form::Broadleaf => dna.tip_radius_m.clamp(0.004, 0.007),
        };

        let name: &'static str = match (form, leaf) {
            (Form::Fern, _) => "fern",
            (Form::Shrub, _) => "shrub",
            (Form::Conifer, LeafShape::PineTuft) => "pine",
            (Form::Conifer, _) => "conifer",
            (Form::Broadleaf, LeafShape::OakLobed) => "oak",
            (Form::Broadleaf, LeafShape::Palmate) => "maple",
            (Form::Broadleaf, LeafShape::Birch) => "birch",
            (Form::Broadleaf, _) => "broadleaf",
        };

        Self {
            name,
            form,
            crown,
            height,
            crown_base,
            crown_radius,
            points,
            step,
            tropism,
            droop,
            pipe,
            twig,
            leaf,
            leaf_len,
            leaf_aspect,
            leaf_density,
            evergreen,
            bark,
            leaf_spring,
            leaf_summer,
            leaf_autumn,
            bark_pattern,
            girth,
            leader,
        }
    }
}

/// Convenience wrapper for [`Species::from_catalog_dna`].
#[must_use]
pub fn from_catalog_dna(
    view: &foreplay_core::arbor_catalog::SpeciesDnaView<'_>,
    pheno: Option<&foreplay_core::arbor_catalog::PhenologyDna>,
) -> Species {
    Species::from_catalog_dna(view, pheno)
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_core::arbor_catalog::{SpeciesCategory, SpeciesDnaTable, SpeciesQuery};

    #[test]
    fn catalog_dna_converts_and_grows_oak_maple_pine_and_fern() {
        let tbl = SpeciesDnaTable::embedded();
        assert_eq!(tbl.len(), 2237);

        let queries = [
            (
                SpeciesQuery {
                    category: Some(SpeciesCategory::Tree),
                    substring: Some("English Oak"),
                    limit: Some(1),
                    ..Default::default()
                },
                Form::Broadleaf,
                LeafShape::OakLobed,
                false,
            ),
            (
                SpeciesQuery {
                    category: Some(SpeciesCategory::Tree),
                    substring: Some("Red Maple"),
                    limit: Some(1),
                    ..Default::default()
                },
                Form::Broadleaf,
                LeafShape::Palmate,
                false,
            ),
            (
                SpeciesQuery {
                    category: Some(SpeciesCategory::Tree),
                    substring: Some("Scots Pine"),
                    limit: Some(1),
                    ..Default::default()
                },
                Form::Conifer,
                LeafShape::PineTuft,
                true,
            ),
            (
                SpeciesQuery {
                    category: Some(SpeciesCategory::Fern),
                    limit: Some(1),
                    ..Default::default()
                },
                Form::Fern,
                LeafShape::FernFrond,
                false,
            ),
        ];

        for (query, exp_form, exp_leaf, check_evergreen) in queries {
            let hits = tbl.search(&query);
            assert!(!hits.is_empty(), "expected catalog match for {query:?}");
            let view = tbl.view(usize::from(hits[0])).expect("valid catalog view");
            let pheno = tbl.get_phenology_by_id(view.dna.id);
            let sp = Species::from_catalog_dna(&view, pheno.as_ref());
            assert_eq!(sp.form, exp_form, "wrong form for {}", view.common_name);
            assert_eq!(sp.leaf, exp_leaf, "wrong leaf for {}", view.common_name);
            if check_evergreen {
                assert!(sp.evergreen, "expected {} evergreen", view.common_name);
            }

            let model = crate::grow::grow(&sp, 42);
            assert!(
                !model.leaves.is_empty(),
                "{} grew with zero leaves",
                view.common_name
            );
            assert!(
                model.height.is_finite() && model.height > 0.3 && model.radius.is_finite(),
                "{} invalid bounds: h={} r={}",
                view.common_name,
                model.height,
                model.radius
            );
            assert!(
                model
                    .bark
                    .iter()
                    .all(|v| v.pos.iter().all(|c| c.is_finite())),
                "{} has non-finite bark vertices",
                view.common_name
            );
            assert!(
                model
                    .leaves
                    .iter()
                    .all(|l| l.pos.iter().all(|c| c.is_finite()) && l.size.is_finite() && l.size > 0.0),
                "{} has non-finite leaves",
                view.common_name
            );
        }
    }

    #[test]
    fn catalog_dna_converts_all_2237_species_within_valid_bounds() {
        let tbl = SpeciesDnaTable::embedded();
        assert_eq!(tbl.len(), 2237);
        for i in 0..tbl.len() {
            let view = tbl.view(i).expect("valid view");
            let pheno = tbl.get_phenology_by_id(view.dna.id);
            let sp = Species::from_catalog_dna(&view, pheno.as_ref());
            assert!(sp.height.0.is_finite() && sp.height.0 > 0.0);
            assert!(sp.height.1.is_finite() && sp.height.1 >= sp.height.0);
            assert!(sp.crown_radius.is_finite() && sp.crown_radius > 0.0);
            assert!(sp.leaf_len.is_finite() && sp.leaf_len > 0.0);
            assert!(sp.leaf_aspect.is_finite() && sp.leaf_aspect > 0.0);
            assert!(sp.bark_pattern <= 4);
            for col in [sp.bark, sp.leaf_spring, sp.leaf_summer, sp.leaf_autumn] {
                assert!(col.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
            }
        }
    }
}
