// SPDX-License-Identifier: MPL-2.0
//! Every landmark recipe in one list (`foreplay-polyamour::landmark_set`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A set is a `pub const SET: &[Landmark]` in the file of its recipes; add one line for it to
//! [`SETS`]. Tools, games and pickers read this list, so a landmark that is not in it is not part
//! of the released set. How to write a recipe: `docs/design/polymour-overhaul/BUILDING_KIT.md`.

use crate::building_model::BuildingModel;
use crate::iron_glass_landmarks::{FairSpec, SutroSpec, exposition_hall, sutro_baths};
use crate::roman_landmarks::{
    AqueductSpec, ColosseumSpec, PantheonSpec, TriumphSpec, aqueduct, colosseum, pantheon,
    triumphal_arch,
};
use crate::temple::{TempleSpec, temple};
use crate::white_house::{WhiteHouseSpec, white_house};

#[derive(Clone, Copy, Debug)]
pub struct Landmark {
    /// Lower case with underscores; unique over all sets.
    pub id: &'static str,
    pub name: &'static str,
    pub place: &'static str,
    /// Year it was finished; negative = BC.
    pub year: i32,
    pub style: &'static str,
    /// The drawing: the measures of the real building, ruler-straight. For measuring and for
    /// further work on the model; what people see comes from [`Landmark::build`].
    pub build: fn() -> Result<BuildingModel, String>,
}

impl Landmark {
    /// The building as it stands: nothing in it is quite straight, more so the older it is
    /// ([`BuildingModel::never_flat`]).
    pub fn build(&self) -> Result<BuildingModel, String> {
        Ok(self.lived_in((self.build)()?))
    }

    fn lived_in(&self, mut m: BuildingModel) -> BuildingModel {
        m.never_flat(self.id, self.year);
        m
    }

    /// The model with large walls and floors cut into blocks, every piece a closed solid that stands or hangs on another, and with all its
    /// real joints: what a wrecker needs. Takes seconds for the large ones, so keep the result; use
    /// [`Landmark::build`] for looking.
    pub fn build_solid(&self) -> Result<BuildingModel, String> {
        let mut m = (self.build)()?;
        m.cut_large(7.0);
        m.make_solid(0.5);
        Ok(self.lived_in(m))
    }

    /// The light form for seeing it from afar: the recipe's own far form when [`FAR`] lists
    /// one, otherwise the model with only the pieces that can be seen from outside
    /// ([`crate::landmark_far::far_of`]). Same storeys, each piece on the same storey as in the
    /// full model, so the full pieces can be swapped in storey by storey before it breaks.
    pub fn build_far(&self) -> Result<BuildingModel, String> {
        match FAR.iter().find(|(id, _)| *id == self.id) {
            Some((_, far)) => Ok(self.lived_in(far()?)),
            None => Ok(self.lived_in(crate::landmark_far::far_of(&(self.build)()?))),
        }
    }
}

/// Landmarks with a far form of their own, by id.
pub const FAR: &[(&str, fn() -> Result<BuildingModel, String>)] = &[];

/// One line per set.
pub const SETS: &[(&str, &[Landmark])] = &[
    ("Classical", CLASSICAL),
    ("Roman", ROMAN),
    ("Iron and glass", IRON_GLASS),
    ("Woods", crate::woods_cabin::SET),
    ("Bridges", crate::stone_bridge::SET),
    ("Desert tents", crate::caravan_tent::SET),
    ("Morocco", crate::morocco_riad::SET),
    ("Morocco kasbahs", crate::morocco_kasbah::SET),
    ("Morocco mosques", crate::morocco_mosque::SET),
    ("Gothic", crate::gothic_landmarks::SET),
    ("Great domes", crate::dome_landmarks::SET),
    (
        "San Francisco and the World's Fairs",
        crate::sf_fair_landmarks::SET,
    ),
    ("San Francisco Victorians", crate::sf_victorian::SET),
    ("San Francisco Civic Center", crate::sf_civic::SET),
    ("Chicago fair of 1893", crate::fair_landmarks::CHICAGO),
    ("Chicago Court of Honor", crate::fair_court_of_honor::SET),
    (
        "San Francisco fair of 1915",
        crate::fair_palace_of_fine_arts::SET,
    ),
    ("Skyline", crate::skyline_kit::SET),
    ("Washington", crate::us_landmarks::WASHINGTON),
    ("New York", crate::us_landmarks::NEW_YORK),
    ("Great mosques", crate::mosque_ottoman::SET),
    ("London", crate::city_london::SET),
    ("Paris", crate::city_paris::SET),
    ("Berlin", crate::city_berlin::SET),
    ("Giza", crate::giza_khufu::SET),
    ("Giza, the younger pyramids", crate::giza_khafre::SET),
    ("Giza, the Sphinx", crate::giza_sphinx::SET),
];

/// All landmarks of all sets.
pub fn landmarks() -> impl Iterator<Item = &'static Landmark> {
    SETS.iter().flat_map(|s| s.1)
}

pub fn landmark(id: &str) -> Option<&'static Landmark> {
    landmarks().find(|l| l.id == id)
}

/// Turns the error of a recipe into text, for [`Landmark::build`].
pub fn built<E: ToString>(r: Result<BuildingModel, E>) -> Result<BuildingModel, String> {
    r.map_err(|e| e.to_string())
}

const CLASSICAL: &[Landmark] = &[
    Landmark {
        id: "white_house",
        name: "White House",
        place: "Washington",
        year: 1800,
        style: "Neoclassical",
        build: || built(white_house(&WhiteHouseSpec::default())),
    },
    Landmark {
        id: "greek_temple",
        name: "Doric temple",
        place: "Athens",
        year: -438,
        style: "Greek",
        build: || built(temple(&TempleSpec::default())),
    },
    Landmark {
        id: "roman_temple",
        name: "Corinthian temple",
        place: "Nimes",
        year: 2,
        style: "Roman",
        build: || built(temple(&TempleSpec::roman())),
    },
];

const ROMAN: &[Landmark] = &[
    Landmark {
        id: "colosseum",
        name: "Colosseum",
        place: "Rome",
        year: 80,
        style: "Roman",
        build: || built(colosseum(&ColosseumSpec::default())),
    },
    Landmark {
        id: "pantheon",
        name: "Pantheon",
        place: "Rome",
        year: 126,
        style: "Roman",
        build: || built(pantheon(&PantheonSpec::default())),
    },
    Landmark {
        id: "aqueduct",
        name: "Pont du Gard",
        place: "Vers-Pont-du-Gard",
        year: 50,
        style: "Roman",
        build: || built(aqueduct(&AqueductSpec::default())),
    },
    Landmark {
        id: "arch_of_constantine",
        name: "Arch of Constantine",
        place: "Rome",
        year: 315,
        style: "Roman",
        build: || built(triumphal_arch(&TriumphSpec::default())),
    },
    Landmark {
        id: "arch_of_titus",
        name: "Arch of Titus",
        place: "Rome",
        year: 81,
        style: "Roman",
        build: || built(triumphal_arch(&TriumphSpec::titus())),
    },
];

const IRON_GLASS: &[Landmark] = &[
    Landmark {
        id: "sutro_baths",
        name: "Sutro Baths",
        place: "San Francisco",
        year: 1896,
        style: "Iron and glass",
        build: || built(sutro_baths(&SutroSpec::default()).map(|r| r.0)),
    },
    Landmark {
        id: "fair_hall",
        name: "World's Fair hall",
        place: "Chicago",
        year: 1893,
        style: "Iron and glass",
        build: || built(exposition_hall(&FairSpec::default()).map(|r| r.0)),
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn landmark_ids_are_unique() {
        let mut ids: Vec<_> = landmarks().map(|l| l.id).collect();
        ids.sort_unstable();
        assert!(ids.windows(2).all(|w| w[0] != w[1]), "{ids:?}");
        assert!(ids.iter().all(|i| landmark(i).is_some()));
    }

    #[test]
    fn landmark_recipes_all_build() {
        std::thread::scope(|s| {
            for l in landmarks() {
                s.spawn(|| {
                    let m = (l.build)().unwrap_or_else(|e| panic!("{}: {e}", l.id));
                    let n = m.pieces.len();
                    assert!((10..70_000).contains(&n), "{}: {n} pieces", l.id);
                    let (lo, hi) = m.bounds().expect("empty");
                    assert!(
                        lo.is_finite() && hi.is_finite() && (hi - lo).min_element() > 0.5,
                        "{}",
                        l.id
                    );
                    println!("{}: {n} pieces, {:.1} m high", l.id, hi.y - lo.y);
                });
            }
        });
    }
}
