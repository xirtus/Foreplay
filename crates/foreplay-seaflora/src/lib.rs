// SPDX-License-Identifier: MPL-2.0
//! # Flora under water
//!
//! A plant, a seed and a detail level go in, a mesh comes out. Every level of one seed is cut from
//! the same grown plant, so a change of level never changes its shape.
//!
//! ```
//! use foreplay_seaflora::{SeaLod, SeaPlant, grow};
//! let tuft = grow(SeaPlant::TurtleGrass, 7, SeaLod::Near);
//! assert!(tuft.triangles() < 700);
//! ```
//!
//! Plants stand with their root at the origin and grow up along `y`. Draw them with
//! [`SWAY_WGSL`] in the vertex shader (the water moves them) and [`SKIN_WGSL`] in the fragment
//! shader (wrinkles, veins and crust close up). See `docs/design/sea-flora.md`.
pub mod bed;
pub mod cove;
pub mod drape;
pub mod frill;
pub mod grass;
pub mod kelp;
pub mod kinds;
pub mod mesh;
pub mod reef;
pub mod rng;
pub mod sargassum;
pub mod style;
pub mod sway;

pub use mesh::{SeaMesh, SeaVertex, Skin};
pub use style::{Dial, Ground, Habit, Knob, MATERIALS, Style, habit, knobs};

/// `sea_sway`: moves a vertex with the water. For the vertex shader.
pub const SWAY_WGSL: &str = include_str!("../shaders/sway.wgsl");
/// `sea_skin`: colour, relief and gloss of the surface close up. For the fragment shader.
pub const SKIN_WGSL: &str = include_str!("../shaders/skin.wgsl");

/// How finely a plant is cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SeaLod {
    /// Within an arm's length or two.
    Hero,
    /// To about 6 m.
    Near,
    /// To about 15 m.
    Middle,
    /// To the end of sight.
    Far,
}

impl SeaLod {
    pub const ALL: [Self; 4] = [Self::Hero, Self::Near, Self::Middle, Self::Far];

    /// Picks one of four numbers, in the order of [`SeaLod::ALL`].
    pub(crate) const fn pick<T: Copy>(self, of: [T; 4]) -> T {
        of[self as usize]
    }
}

/// Everything that can be asked for by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SeaPlant {
    /// *Thalassia*: broad straps, the meadow of warm sandy bays.
    TurtleGrass,
    /// *Syringodium*: thin round leaves, grows between turtle grass.
    ManateeGrass,
    /// *Sargassum fluitans*: a sprig of the golden weed that floats in rafts. Its origin lies on
    /// the surface of the sea.
    Sargassum,
    /// *Halimeda*: chains of green chalky discs.
    Halimeda,
    /// The short fuzz that covers bare reef rock.
    Turf,
    /// *Ulva*: thin green frilled sheets.
    SeaLettuce,
    /// *Padina*: curled fans with chalky bands.
    PeacocksTail,
    /// *Macrocystis* in 12 m of water. For any other depth, see [`kelp::KelpSpec`].
    GiantKelp,
    /// *Laminaria setchellii*: a knee-high stalk with a blade split into straps.
    Oarweed,
    /// *Pterygophora*: a woody trunk with two rows of straps, waist high.
    WalkingKelp,
    /// *Chondracanthus*: broad rough sheets, wine red.
    RedSheet,
    /// *Plocamium*: crimson bushes, branched like combs.
    SeaComb,
    /// *Calliarthron*: stony pink twigs of beads.
    CoralWeed,
}

impl SeaPlant {
    pub const ALL: [Self; 13] = [
        Self::TurtleGrass,
        Self::ManateeGrass,
        Self::Sargassum,
        Self::Halimeda,
        Self::Turf,
        Self::SeaLettuce,
        Self::PeacocksTail,
        Self::GiantKelp,
        Self::Oarweed,
        Self::WalkingKelp,
        Self::RedSheet,
        Self::SeaComb,
        Self::CoralWeed,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::TurtleGrass => "turtle-grass",
            Self::ManateeGrass => "manatee-grass",
            Self::Sargassum => "sargassum",
            Self::Halimeda => "halimeda",
            Self::Turf => "turf",
            Self::SeaLettuce => "sea-lettuce",
            Self::PeacocksTail => "peacocks-tail",
            Self::GiantKelp => "giant-kelp",
            Self::Oarweed => "oarweed",
            Self::WalkingKelp => "walking-kelp",
            Self::RedSheet => "red-sheet",
            Self::SeaComb => "sea-comb",
            Self::CoralWeed => "coral-weed",
        }
    }

    /// The name to show.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::TurtleGrass => "Turtle grass",
            Self::ManateeGrass => "Manatee grass",
            Self::Sargassum => "Sargassum",
            Self::Halimeda => "Halimeda",
            Self::Turf => "Turf",
            Self::SeaLettuce => "Sea lettuce",
            Self::PeacocksTail => "Peacock's tail",
            Self::GiantKelp => "Giant kelp",
            Self::Oarweed => "Oarweed",
            Self::WalkingKelp => "Walking kelp",
            Self::RedSheet => "Red sheet",
            Self::SeaComb => "Sea comb",
            Self::CoralWeed => "Coral weed",
        }
    }

    /// How light its leaves are on average, for a picked colour to keep their light and dark.
    pub(crate) const fn body(self) -> f32 {
        match self {
            Self::TurtleGrass => 0.095,
            Self::ManateeGrass => 0.099,
            Self::Sargassum => 0.186,
            Self::Halimeda => 0.103,
            Self::Turf => 0.063,
            Self::SeaLettuce => 0.111,
            Self::PeacocksTail => 0.122,
            Self::GiantKelp => 0.086,
            Self::Oarweed => 0.049,
            Self::WalkingKelp => 0.051,
            Self::RedSheet => 0.026,
            Self::SeaComb => 0.038,
            Self::CoralWeed => 0.155,
        }
    }
}

/// Grows one plant as it is in nature. To change it, see [`Style`].
#[must_use]
pub fn grow(plant: SeaPlant, seed: u64, lod: SeaLod) -> SeaMesh {
    Style::new(plant).grow(seed, lod)
}
