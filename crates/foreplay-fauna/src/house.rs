//! House cats: one cat fitted to photographs, and the dials that turn it into
//! the breeds.
//!
//! Dials: `body.size`, `body.stout`, `body.long`, `leg.long`, `neck.thick`,
//! `head.size`, `ear.size`, `ear.wide`, `tail.long`, `coat.long`, `coat.white`
//! (from none at -1 to nearly all of it). Picks: `coat.colour`, `coat.pattern`,
//! `eye.colour`.

use crate::breed::{Breed, Dials};
use crate::cat_coat::Cat;
use crate::cats::{HOUSE, HOUSE_BUILD, Kind};
use crate::dog::span;
use crate::lion_body;
use crate::house_coat::{BLACK, BLUE, BROWN, CREAM, Fur, Marks, RED, SEAL, SILVER};
use crate::plan::Plan;
use foreplay_eyes::AnimalEye;

/// The cat of the fields and the streets, a brown tabby.
pub const SHORTHAIR: Breed = Breed {
    name: "shorthair",
    dials: &[("coat.white", -1.0)],
    picks: &[("coat.colour", "brown"), ("coat.pattern", "mackerel")],
};

pub const SILVER_TABBY: Breed = Breed {
    name: "silver tabby",
    dials: &[("coat.white", -1.0)],
    picks: &[("coat.colour", "silver"), ("coat.pattern", "mackerel")],
};

pub const RED_TABBY: Breed = Breed {
    name: "red tabby",
    dials: &[("coat.white", -0.45), ("body.stout", 0.2)],
    picks: &[("coat.colour", "red"), ("coat.pattern", "mackerel"), ("eye.colour", "copper")],
};

pub const TUXEDO: Breed = Breed {
    name: "tuxedo",
    dials: &[("coat.white", -0.55)],
    picks: &[("coat.colour", "black"), ("coat.pattern", "plain"), ("eye.colour", "green")],
};

pub const CALICO: Breed = Breed {
    name: "calico",
    dials: &[("coat.white", 0.25)],
    picks: &[("coat.colour", "black"), ("coat.pattern", "patches"), ("eye.colour", "green")],
};

/// Slender, with large ears and points.
pub const SIAMESE: Breed = Breed {
    name: "siamese",
    dials: &[
        ("body.stout", -0.7),
        ("body.long", 0.4),
        ("leg.long", 0.5),
        ("neck.thick", -0.6),
        ("head.size", -0.2),
        ("ear.size", 0.7),
        ("ear.wide", 0.4),
        ("tail.long", 0.6),
        ("coat.long", -0.5),
        ("coat.white", -1.0),
    ],
    picks: &[("coat.colour", "seal"), ("coat.pattern", "points"), ("eye.colour", "blue")],
};

/// Broad and round, in dense grey blue.
pub const BRITISH_SHORTHAIR: Breed = Breed {
    name: "british shorthair",
    dials: &[
        ("body.size", 0.3),
        ("body.stout", 0.9),
        ("leg.long", -0.4),
        ("neck.thick", 0.8),
        ("head.size", 0.5),
        ("ear.size", -0.6),
        ("tail.long", -0.4),
        ("coat.long", 0.15),
        ("coat.white", -1.0),
    ],
    picks: &[("coat.colour", "blue"), ("coat.pattern", "plain"), ("eye.colour", "copper")],
};

/// The largest, in a shaggy coat.
pub const MAINE_COON: Breed = Breed {
    name: "maine coon",
    dials: &[
        ("body.size", 1.0),
        ("body.stout", 0.3),
        ("body.long", 0.5),
        ("neck.thick", 0.4),
        ("ear.size", 0.5),
        ("tail.long", 0.7),
        ("coat.long", 1.0),
        ("coat.white", -1.0),
    ],
    picks: &[("coat.colour", "brown"), ("coat.pattern", "mackerel"), ("eye.colour", "green")],
};

pub const ALL: &[Breed] = &[
    SHORTHAIR,
    SILVER_TABBY,
    RED_TABBY,
    TUXEDO,
    CALICO,
    SIAMESE,
    BRITISH_SHORTHAIR,
    MAINE_COON,
];

fn fur(d: &Dials) -> Fur {
    let marks = match d.picked("coat.pattern") {
        Some("plain") => Marks::Plain,
        Some("patches") => Marks::Patches,
        Some("points") => Marks::Points,
        _ => Marks::Mackerel,
    };
    Fur {
        marks,
        bare: 0.5 * (1.0 + d.get("coat.white")),
        long: span(d.get("coat.long"), 0.55, 1.0, 2.4),
        ..match d.picked("coat.colour") {
            Some("silver") => SILVER,
            Some("red") => RED,
            Some("cream") => CREAM,
            Some("black") => BLACK,
            Some("blue") => BLUE,
            Some("seal") => SEAL,
            _ => BROWN,
        }
    }
}

impl Plan {
    /// A house cat of these dials.
    pub fn house_cat(d: &Dials, seed: u64) -> Self {
        let g = |name: &str| d.get(name);
        let mut build = HOUSE_BUILD;
        let stout = g("body.stout");
        build.tail[0] *= span(g("tail.long"), 0.70, 1.0, 1.25);
        let size = span(g("body.size"), 0.85, 1.0, 1.25);
        let mut bare = lion_body::HOUSE;
        bare.grown = size;
        bare.leg = span(g("leg.long"), 0.88, 1.0, 1.10);
        bare.long = span(g("body.long"), 0.92, 1.0, 1.09);
        bare.stout[0] *= span(stout, 0.92, 1.0, 1.20);
        bare.stout[1] *= span(stout, 0.95, 1.0, 1.25) * span(g("neck.thick"), 0.88, 1.0, 1.15);
        let limb = span(stout, 0.90, 1.0, 1.25);
        bare.thick = bare.thick.map(|leg| leg.map(|k| k * limb));
        bare.paws = bare.paws.map(|w| w * span(stout, 0.92, 1.0, 1.18));
        let mut face = HOUSE;
        let [root, tip] = face.ear;
        let tall = span(g("ear.size"), 0.74, 1.0, 1.28);
        face.ear[1] = std::array::from_fn(|i| root[i] + (tip[i] - root[i]) * tall);
        face.cup[0] *= span(g("ear.wide"), 0.85, 1.0, 1.20);
        let mut plan = Self::cat(
            seed,
            &Kind {
                name: "house cat",
                who: Cat::House,
                sight: match d.picked("eye.colour") {
                    Some("blue") => AnimalEye::CatBlue,
                    Some("green") => AnimalEye::CatGreen,
                    Some("copper") => AnimalEye::CatCopper,
                    _ => AnimalEye::HouseCat,
                },
                face,
                build,
                bare: Some(bare),
                size: 0.36 * size,
                // The head of a large cat is not as much larger as its body.
                big: size.powf(0.7) * span(g("head.size"), 0.93, 1.0, 1.08),
                mass: 4.3 * size.powi(3) * span(stout, 0.80, 1.0, 1.30),
                lean: 0.18 - 0.08 * stout,
            },
        );
        plan.skin.fur = Some(fur(d));
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dial_turns_only_its_own_part() {
        let plain = Plan::house_cat(&Dials::default(), 3);
        let mut d = Dials::default();
        d.turn("ear.size", 1.0);
        let eared = Plan::house_cat(&d, 3);
        let tall = |p: &Plan| {
            let ear = p.bones[crate::plan::bone::EAR_L];
            ear.head.distance(ear.tail) / p.skin.size
        };
        assert!(tall(&eared) > 1.2 * tall(&plain), "{} {}", tall(&eared), tall(&plain));
        assert_eq!(plain.bones[crate::plan::bone::CHEST].head, eared.bones[crate::plan::bone::CHEST].head);
    }

    #[test]
    fn a_kitten_of_two_breeds_lies_between_them() {
        let [a, b]: [Dials; 2] = [(&SIAMESE).into(), (&MAINE_COON).into()];
        let kitten = Dials::mix(&[(&a, 0.5), (&b, 0.5)], &[], 7);
        let high = |d: &Dials| Plan::house_cat(d, 3).skin.size;
        let (low, mid, top) = (high(&a), high(&kitten), high(&b));
        assert!(low < mid && mid < top, "{low} {mid} {top}");
        let coat = kitten.picked("coat.pattern");
        assert!(coat == a.picked("coat.pattern") || coat == b.picked("coat.pattern"));
    }

    #[test]
    fn every_breed_grows_whole() {
        for b in ALL {
            let body = Plan::house_cat(&b.into(), 5).grow(0.014);
            assert!(body.vertices.len() > 1000, "{}", b.name);
            assert!(body.vertices.iter().all(|v| v.pos.is_finite() && v.colour.is_finite() && v.hair >= 0.0), "{}", b.name);
        }
    }
}
