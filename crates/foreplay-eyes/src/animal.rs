// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Animal eyes: the same two shells, iris and optics as a person's, with the
//! proportions of the animal.
//!
//! Most of what an animal shows of its eye is cornea. Its white is brown and
//! hides behind the lids. Grazers have a bar for a pupil, which keeps the
//! horizon in view, with dark grapes of iris that shade it from above; small
//! cats have an upright oval. Whales, dolphins and rays let a flap down over
//! theirs, which leaves a smile. A fish has a round lens too big for its
//! pupil, and a gap beside it towards the nose.
//!
//! Shapes and colours were judged by eye on photographs of each kind.

use bevy_math::Vec3;

use crate::pigment::{Pigment, stroma_albedo};
use crate::{Cells, EyeAnatomy, EyeRecipe, EyeSurface, IrisRecipe, ScleraRecipe};

/// Whose eye it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnimalEye {
    /// Dark brown, a wide bar.
    Horse,
    /// Almost black brown, a pupil that lies.
    Zebra,
    /// Nearly black, a wide bar.
    Deer,
    /// Small, dark brown, round.
    Bear,
    /// Small, nearly black, round.
    Raccoon,
    /// A black bead: all pupil.
    Mouse,
    /// Amber to yellow, round.
    Wolf,
    /// The same, a little greener, and orange below the pupil.
    WolfMale,
    /// Brown, round, with a lighter ring inside.
    Dog,
    /// Ice blue, a dark rim.
    DogBlue,
    /// A lighter brown, the ring of the iris plain to see.
    DogBrown,
    /// The same colour, in the large soft eye of a dog with hanging ears.
    DogWarm,
    /// Dark brown, under the heavy lids of a dog with loose skin.
    DogHeavy,
    /// Amber to tan, an upright oval.
    Lynx,
    /// Grey green to amber, round. A cat this large has a round pupil.
    Puma,
    /// Amber, round.
    Lion,
    /// A young lioness, browner than an old lion's.
    Lioness,
    /// Yellow gold, round.
    Tiger,
    /// Ice blue, round.
    WhiteTiger,
    /// Between green and yellow, round.
    Leopard,
    /// Yellow, the pupil upright.
    Bobcat,
    /// Gold green, the pupil upright.
    HouseCat,
    /// Blue, as cats with points have it.
    CatBlue,
    CatGreen,
    CatCopper,
    /// Blood red, round. Birds' eyes are nearly all iris and pupil.
    Condor,
    /// Pale yellow, a small round pupil.
    Flamingo,
    /// A black bead.
    Hummingbird,
    /// Straw yellow, round.
    Macaw,
    /// Olive green, darker round the pupil.
    Toucan,
    /// Very large, brown; the pupil closes to an upright drop.
    SeaLion,
    /// A true seal: very large and dark, a red brown iris.
    Seal,
    /// Small and nearly black.
    SeaOtter,
    /// Silver blue with a bright rim, drawn out to the nose, no lids.
    Garibaldi,
    /// Pale green gold, a lying oval.
    LeopardShark,
    /// Dark, with a fringed flap over the pupil.
    BatRay,
    /// Nearly black, large, a pale ring where the iris ends.
    Manta,
    /// Dark red brown, a lying bar under a heavy fringe.
    Camel,
    /// Dark brown, a wide bar under a low fringe.
    Cow,
    /// A pink pig's: small, dark plum, with pale lashes; its white is pale too.
    Pig,
    /// Small and brown.
    Boar,
    /// Bright yellow, round, very large.
    Owl,
    /// Dark brown, round.
    Crow,
    /// Orange red, a small round pupil.
    Chicken,
    /// Gold to copper, drawn out to the nose, no lids.
    Salmon,
    /// Nearly black with a thin pale ring round the pupil.
    Turtle,
    /// Dark blue, round. It looks black from afar.
    WhiteShark,
    /// Small and black brown, a round pupil, no lid that shuts.
    WhaleShark,
    /// Small and dark, a thin blue rim, no lid that shuts.
    GoblinShark,
    Hammerhead,
    ReefShark,
    /// Dark brown with a pale blue rim; a flap over the pupil.
    Orca,
    /// Brown with a pale blue rim; a flap over the pupil.
    Dolphin,
    /// Brown, small for the size of its owner; a flap over the pupil.
    BlueWhale,
    /// Dark brown; a flap over the pupil.
    SpermWhale,
    /// Dark brown, small, a round pupil.
    Manatee,
    /// Rainbow trout.
    Trout,
    /// Common carp and koi.
    Carp,
    /// Bluebarred parrotfish.
    Parrotfish,
    /// Rainbow wrasses: a copper ring in sea green.
    Wrasse,
    /// Yellowfin tuna.
    Tuna,
    /// Pacific rockfishes: gold and red, darkly veiled.
    Rockfish,
    /// Lingcod: clear yellow gold.
    Lingcod,
    /// Blue and black rockfish: near black, a ring of dull bronze.
    BlueRockfish,
    /// Angelfishes, butterflyfishes and tangs: near black, a fine gold ring.
    ReefDark,
    /// Yellow gold: yellow tang, sergeant major, sea basses.
    ReefGold,
    /// Balloonfish: a wide pupil with a green glitter, a thin gold rim.
    Porcupine,
    /// Green jack: a ring of gold round the pupil, smoky brown outside.
    Jack,
    /// Dorado: nearly all pupil, the rest dark bronze.
    Dorado,
    /// Sardine, roosterfish: bright silver.
    Silverside,
    /// Anchovies: white silver, bluish grey at its edge.
    Anchovy,
    /// Halibut: a ball of speckled skin, a dark pupil in a gold rim with a flap
    /// over it.
    Halibut,
    /// Anglerfish of the deep: a small milky eye with a clear lens in it.
    Angler,
    /// Giant Pacific octopus: copper on white, with a level bar for a pupil.
    Octopus,
    /// Squids: mother of pearl, with a small round pupil.
    Squid,
    /// Our own Kraken: embers round a bar.
    Kraken,
    /// Sheephead: red.
    Sheephead,
    /// Red piranha: pale silver with a dark bar.
    Piranha,
    /// Green moray: a pale ring in a bright blue ball.
    Moray,
    /// Olive brown, round.
    Gull,
    /// Pale blue grey, round.
    Pelican,
    /// Emerald green, a small round pupil.
    Cormorant,
    /// Nearly black, round.
    Tern,
    /// Dark brown, a wide round pupil.
    Frigatebird,
    /// Amber brown in a dark ball: gorillas.
    Gorilla,
    /// The same, redder: chimpanzees.
    Chimpanzee,
    /// Warm brown, small.
    Orangutan,
    /// Dark brown.
    Gibbon,
    /// Hazel under a dark brow.
    Mandrill,
    /// Pale amber with a dark edge.
    Macaque,
    /// Nearly black, big in a small face.
    Capuchin,
    /// Sand and grey, freckled, an upright slit; no lids, a clear scale over it.
    Rattlesnake,
    /// Dark bronze, freckled, an upright slit.
    Python,
    /// Nearly black, round.
    Cobra,
    /// Dark brown, a round pupil in a thin gold ring.
    Garter,
    /// The great eye of a jumping spider: blue green round a dark middle.
    Jumper,
    /// A plain eye of a spider: a dark bead.
    Ocellus,
    /// One with a mirror behind it, that looks like a dull pearl.
    Pearl,
    /// Penguins: dark brown, round.
    Emperor,
    /// Brown; in the light its pupil is a pinhole.
    King,
    /// Nearly black, in a pink rim.
    Jackass,
    /// Dark brown, round, the largest of any bird.
    Ostrich,
    /// Red brown under heavy round lids, a short lying bar.
    Hippo,
    /// Gold brown with a small round pupil, deep in dark lids.
    Elephant,
    /// Green gold, an upright slit; it fills the whole opening.
    Crocodile,
    /// Brown to silver, an upright slit.
    Alligator,
    /// Dark amber brown with a large round pupil, high on the side of the head.
    Hare,
    /// So dark that iris and pupil are one, round.
    Squirrel,
    /// Amber under a hard brow, round.
    Eagle,
    /// The sandhill crane: orange.
    Crane,
    /// The greater roadrunner: brown, with a narrow pale ring round the pupil.
    Roadrunner,
    /// Dark brown, round: a mallard's.
    Mallard,
    /// Komodo dragon: brown with a pale ring.
    Komodo,
    /// A pale axolotl's: dark, with a thin pale ring, no lids.
    Axolotl,
    /// American bullfrog: gold round a lying pupil.
    Bullfrog,
    /// American toad: coppery gold, a lying pupil.
    Toad,
    /// Desert tortoise: greenish yellow, flecked.
    Tortoise,
    /// The same of a goose, larger.
    Goose,
    /// And of a turkey.
    Turkey,
    /// The red-tailed hawk: dark red brown when grown.
    Hawk,
    /// A deer's, larger and nearly black.
    Elk,
    /// Grey-brown and mild in naked red skin.
    Vulture,
    /// Yellow to amber, round.
    Coyote,
    /// Dark brown, round: a spotted hyena's.
    Hyena,
    /// Gold to orange, the pupil an upright slit in the light.
    Fox,
    /// Dark amber under a heavy lid, as in the shade of its brow.
    FoxAmber,
    /// American goldfinch. Dark brown with a large round pupil.
    Goldfinch,
}

impl AnimalEye {
    /// Globe radius of a grown animal, in millimetres.
    #[must_use]
    pub fn globe(self) -> f32 {
        match self {
            Self::Horse => 21.0,
            Self::Zebra => 20.5,
            Self::Deer => 15.5,
            Self::Bear => 10.0,
            Self::Raccoon => 6.5,
            Self::Mouse => 1.6,
            Self::Wolf => 11.0,
            Self::WolfMale | Self::Dog | Self::DogBlue | Self::DogBrown | Self::DogWarm | Self::DogHeavy => 11.0,
            Self::Lynx => 11.5,
            Self::Puma => 15.0,
            Self::Lion | Self::Lioness => 20.0,
            Self::Tiger | Self::WhiteTiger => 21.0,
            Self::Leopard => 16.5,
            Self::Bobcat => 11.5,
            Self::HouseCat | Self::CatBlue | Self::CatGreen | Self::CatCopper => 10.9,
            Self::Condor => 9.0,
            Self::Flamingo => 6.8,
            Self::Hummingbird => 1.7,
            Self::Macaw => 6.2,
            Self::Toucan => 5.8,
            Self::SeaLion => 19.0,
            Self::Seal => 19.0,
            Self::SeaOtter => 7.0,
            Self::Garibaldi => 8.3,
            Self::LeopardShark => 11.2,
            Self::BatRay => 11.2,
            Self::Manta => 27.0,
            Self::Camel => 19.0,
            Self::Cow => 17.5,
            Self::Pig | Self::Boar => 12.0,
            Self::Owl => 19.0,
            Self::Crow => 6.6,
            Self::Chicken => 8.3,
            Self::Salmon => 9.0,
            Self::Turtle => 15.0,
            Self::WhiteShark => 21.0,
            Self::WhaleShark => 27.0,
            Self::GoblinShark => 17.0,
            Self::Hammerhead => 18.0,
            Self::ReefShark => 13.0,
            Self::Orca => 24.0,
            Self::Dolphin => 15.0,
            Self::BlueWhale => 74.0,
            Self::SpermWhale => 32.0,
            Self::Manatee => 9.5,
            Self::Trout => 6.5,
            Self::Carp => 6.0,
            Self::Parrotfish => 7.5,
            Self::Wrasse => 2.6,
            Self::Tuna => 21.0,
            Self::Rockfish => 11.0,
            Self::Lingcod => 13.0,
            Self::BlueRockfish => 10.0,
            Self::ReefDark => 5.5,
            Self::ReefGold => 5.0,
            Self::Porcupine => 9.0,
            Self::Jack => 9.0,
            Self::Dorado => 14.0,
            Self::Silverside => 6.5,
            Self::Anchovy => 5.0,
            Self::Halibut => 9.0,
            Self::Angler => 3.0,
            Self::Octopus => 12.0,
            Self::Squid => 8.0,
            Self::Kraken => 460.0,
            Self::Sheephead => 8.0,
            Self::Piranha => 6.5,
            Self::Moray => 6.8,
            Self::Gull => 8.4,
            Self::Pelican => 10.4,
            Self::Cormorant => 7.6,
            Self::Tern => 5.4,
            Self::Frigatebird => 9.6,
            Self::Gorilla => 12.5,
            Self::Chimpanzee => 10.8,
            Self::Orangutan => 10.6,
            Self::Gibbon => 8.4,
            Self::Mandrill => 9.6,
            Self::Macaque => 9.2,
            Self::Capuchin => 8.0,
            Self::Rattlesnake => 2.9,
            Self::Python => 4.2,
            Self::Cobra => 2.4,
            Self::Garter => 2.2,
            Self::Jumper => 0.55,
            Self::Ocellus => 0.35,
            Self::Pearl => 0.30,
            Self::Emperor => 16.0,
            Self::King => 14.0,
            Self::Jackass => 9.4,
            Self::Ostrich => 25.0,
            Self::Hippo => 21.0,
            Self::Elephant => 19.0,
            Self::Crocodile => 14.5,
            Self::Alligator => 13.0,
            Self::Hare => 8.7,
            Self::Squirrel => 5.3,
            Self::Eagle => 13.5,
            Self::Hawk => 10.4,
            Self::Crane => 10.0,
            Self::Mallard => 6.6,
            Self::Komodo => 11.0,
            Self::Axolotl => 1.9,
            Self::Bullfrog => 7.0,
            Self::Toad => 3.5,
            Self::Tortoise => 4.6,
            Self::Goose => 9.0,
            Self::Turkey => 8.6,
            Self::Roadrunner => 8.2,
            Self::Goldfinch => 2.8,
            Self::Elk => 19.0,
            Self::Vulture => 8.6,
            Self::Coyote => 9.8,
            Self::Hyena => 11.5,
            Self::Fox | Self::FoxAmber => 8.4,
        }
    }

    /// Colours of the iris round the pupil and out at its root, for a body
    /// that is seen from too far off for a whole eye.
    #[must_use]
    pub fn rings(self) -> (Vec3, Vec3) {
        match self.look().hue {
            Hue::Melanin(a, b) => (stroma_albedo(a, 0.5), stroma_albedo(b, 0.5)),
            Hue::Cells(c) => (c.inner, c.outer),
        }
    }

    /// What its eye does with light: the hazy rim of the cornea, and the
    /// crystals in the iris of a fish.
    #[must_use]
    pub fn surface(self) -> EyeSurface {
        let (rim_haze, halo, iris_sheen) = match self {
            Self::Squid => (0.35, Vec3::new(1.0, 1.05, 1.15), 0.20),
            Self::Orca | Self::Dolphin | Self::BlueWhale | Self::SpermWhale => {
                (0.60, Vec3::new(1.1, 2.0, 3.6), 0.0)
            }
            Self::Horse | Self::Zebra | Self::Camel | Self::Cow => (0.40, Vec3::new(1.0, 1.3, 1.7), 0.0),
            Self::Hippo | Self::Elephant => (0.45, Vec3::new(1.2, 1.25, 1.3), 0.0),
            Self::Crocodile => (0.35, Vec3::new(1.1, 1.1, 1.1), 0.05),
            // Seen in daylight its eye is one dark brown.
            Self::Alligator => (0.55, Vec3::new(1.0, 1.0, 1.0), 0.0),
            Self::Garibaldi | Self::Salmon => (0.25, Vec3::ONE, 0.16),
            Self::Trout
            | Self::Carp
            | Self::Parrotfish
            | Self::Wrasse
            | Self::Tuna
            | Self::Rockfish
            | Self::Lingcod
            | Self::BlueRockfish
            | Self::ReefDark
            | Self::ReefGold
            | Self::Porcupine
            | Self::Jack
            | Self::Dorado
            | Self::Silverside
            | Self::Anchovy
            | Self::Halibut
            | Self::Angler
            | Self::Octopus
            | Self::Kraken
            | Self::Sheephead
            | Self::Piranha
            | Self::Moray => (0.22, Vec3::ONE, 0.20),
            Self::LeopardShark
            | Self::WhiteShark
            | Self::WhaleShark
            | Self::GoblinShark
            | Self::Hammerhead
            | Self::ReefShark
            | Self::Manta
            | Self::BatRay => (0.35, Vec3::ONE, 0.03),
            _ => (0.30, Vec3::ONE, 0.0),
        };
        let look = self.look();
        EyeSurface {
            rim_haze,
            halo,
            iris_sheen,
            iris_mirror: look.mirror,
            iris_aside: look.aside,
            lens: look.lens,
            lens_milk: look.milk,
            ..EyeSurface::default()
        }
    }

    /// The proportions of its eye and the colours in its iris.
    fn look(self) -> Look {
        const RUFF: [f32; 3] = [0.012, 0.008, 0.006];
        const DARK: Vec3 = Vec3::new(0.05, 0.035, 0.03);
        // Share of cornea, share and form of the pupil, and the colours of
        // the iris round the pupil, out at the root, and at the very edge.
        let look = |clear, open, shape, inner: [f32; 3], outer: [f32; 3], rim: [f32; 3]| Look {
            clear,
            dome: 1.13,
            open,
            shape,
            drop: [0.0, 0.0],
            bite: [0.0, 0.0],
            aside: [0.0, 0.0],
            veil: 0.0,
            fringe: 0.0,
            mirror: 0.0,
            lens: false,
            milk: Vec3::ZERO,
            zone: 0.22,
            hue: Hue::Cells(Cells {
                low: None,
                inner: inner.into(),
                outer: outer.into(),
                rim: rim.into(),
                foil: Vec3::ONE,
                bare: 0.0,
                dots: 0.0,
                pearl: 0.0,
                folds: 0.0,
            }),
            // The brown behind the lids.
            white: Vec3::new(0.20, 0.12, 0.08),
        };
        let round = [1.0, 1.0];
        match self {
            Self::Deer => Look {
                hue: Hue::Melanin(Pigment::new(7.5, 5.0), Pigment::new(6.0, 5.0)),
                ..look(0.80, 0.36, [1.65, 0.85], RUFF, RUFF, RUFF)
            },
            Self::Elk => Look {
                white: DARK,
                hue: Hue::Melanin(Pigment::new(7.0, 5.0), Pigment::new(5.4, 5.0)),
                ..look(0.86, 0.40, [1.65, 0.85], RUFF, RUFF, RUFF)
            },
            Self::Horse => Look {
                // What shows in the corners is dark brown.
                white: Vec3::new(0.055, 0.034, 0.025),
                veil: 0.10,
                fringe: 1.0,
                ..look(
                    0.80,
                    0.34,
                    [1.75, 0.80],
                    [0.015, 0.0068, 0.0036],
                    [0.024, 0.0110, 0.0055],
                    RUFF,
                )
            },
            Self::Zebra => Look {
                veil: 0.05,
                fringe: 1.0,
                ..look(
                    0.80,
                    0.42,
                    [1.60, 0.85],
                    [0.017, 0.009, 0.006],
                    [0.026, 0.013, 0.008],
                    RUFF,
                )
            },
            Self::Camel => Look {
                veil: 0.24,
                fringe: 1.0,
                ..look(
                    0.80,
                    0.32,
                    [1.65, 0.85],
                    [0.026, 0.010, 0.005],
                    [0.046, 0.018, 0.008],
                    RUFF,
                )
            },
            Self::Pig => Look {
                white: Vec3::new(0.30, 0.20, 0.16),
                ..look(0.90, 0.32, [1.12, 0.94], [0.105, 0.062, 0.076], [0.165, 0.104, 0.124], RUFF)
            },
            Self::Boar => Look {
                white: Vec3::new(0.30, 0.20, 0.16),
                ..look(0.76, 0.42, [1.12, 0.94], [0.042, 0.027, 0.018], [0.070, 0.047, 0.032], RUFF)
            },
            Self::Cow => Look {
                veil: 0.12,
                fringe: 0.45,
                ..look(0.80, 0.36, [1.70, 0.84], [0.0085, 0.0045, 0.0030], [0.0130, 0.0062, 0.0038], RUFF)
            },
            Self::Elephant => Look {
                white: Vec3::new(0.090, 0.055, 0.040),
                ..look(
                    0.78, 0.30, [1.05, 1.0], [0.050, 0.026, 0.011], [0.120, 0.064, 0.026],
                    RUFF,
                )
            },
            Self::Hippo => Look {
                white: Vec3::new(0.50, 0.310, 0.235),
                ..look(
                    0.68, 0.20, [1.20, 0.95], [0.021, 0.0072, 0.0044], [0.034, 0.0115, 0.0066],
                    RUFF,
                )
            },
            Self::Crocodile => Look {
                // Crystals behind the brown; how many is a guess.
                mirror: 0.12,
                white: Vec3::new(0.062, 0.048, 0.031),
                ..look(
                    // Its slit too closes to a hair by day.
                    0.90, 0.004, [1.0, 1.0], [0.054, 0.044, 0.023], [0.070, 0.057, 0.031],
                    RUFF,
                )
            },
            Self::Alligator => Look {
                white: Vec3::new(0.013, 0.011, 0.009),
                ..look(
                    // By day the slit closes to a hair, which cannot be seen on so
                    // dark a brown under the clear third lid: here it is a point.
                    0.90, 0.02, [1.0, 1.0],
                    [0.0135, 0.0072, 0.0042],
                    [0.0135, 0.0072, 0.0042],
                    RUFF,
                )
            },
            Self::Bear => look(
                0.76,
                0.42,
                round,
                [0.040, 0.020, 0.010],
                [0.030, 0.015, 0.008],
                RUFF,
            ),
            Self::Raccoon => look(
                0.84,
                0.58,
                round,
                [0.020, 0.012, 0.008],
                [0.016, 0.010, 0.007],
                RUFF,
            ),
            Self::Mouse => look(
                0.92,
                0.80,
                round,
                [0.0035, 0.0028, 0.0026],
                [0.0035, 0.0028, 0.0026],
                RUFF,
            ),
            Self::Wolf => Look {
                white: Vec3::new(0.045, 0.030, 0.022),
                zone: 0.44,
                ..look(
                    0.68,
                    0.27,
                    round,
                    [0.225, 0.196, 0.092],
                    [0.160, 0.126, 0.054],
                    RUFF,
                )
            },
            Self::Dog => Look {
                white: Vec3::new(0.11, 0.075, 0.060),
                zone: 0.44,
                ..look(
                    0.70,
                    0.36,
                    round,
                    [0.014, 0.0065, 0.004],
                    [0.007, 0.0035, 0.0025],
                    RUFF,
                )
            },
            Self::DogBrown | Self::DogWarm | Self::DogHeavy => {
                let dim = match self {
                    Self::DogWarm => 0.55,
                    Self::DogHeavy => 0.42,
                    _ => 1.0,
                };
                let mut its = Self::Dog.look();
                if let Hue::Cells(c) = &mut its.hue {
                    c.outer = Vec3::new(0.040, 0.0165, 0.0065) * dim;
                    c.inner = Vec3::new(0.050, 0.021, 0.0075) * dim;
                }
                its.open = if self == Self::DogWarm { 0.42 } else { 0.36 };
                its
            }
            Self::DogBlue => Look {
                white: Vec3::new(0.10, 0.075, 0.066),
                zone: 0.44,
                ..look(
                    0.70,
                    0.33,
                    round,
                    [0.135, 0.215, 0.300],
                    [0.085, 0.150, 0.235],
                    RUFF,
                )
            },
            Self::WolfMale => {
                let mut its = Self::Wolf.look();
                if let Hue::Cells(c) = &mut its.hue {
                    c.outer = Vec3::new(0.465, 0.328, 0.138);
                    c.low = Some(Vec3::new(0.480, 0.320, 0.130));
                    c.rim = Vec3::new(0.060, 0.038, 0.018);
                }
                its.open = 0.275;
                its.shape = [1.04, 0.96];
                its
            }
            Self::Lynx => look(
                0.82,
                0.17,
                [0.78, 1.22],
                [0.255, 0.238, 0.180],
                [0.228, 0.204, 0.145],
                RUFF,
            ),
            Self::Puma => Look {
                white: Vec3::new(0.045, 0.030, 0.022),
                zone: 0.40,
                ..look(
                    0.74,
                    0.24,
                    round,
                    [0.088, 0.080, 0.050],
                    [0.150, 0.146, 0.098],
                    RUFF,
                )
            },
            Self::Lion => Look {
                white: Vec3::new(0.045, 0.030, 0.022),
                zone: 0.40,
                ..look(
                    0.66,
                    0.23,
                    round,
                    [0.105, 0.069, 0.030],
                    [0.178, 0.122, 0.055],
                    RUFF,
                )
            },
            Self::Lioness => Look {
                white: Vec3::new(0.045, 0.030, 0.022),
                zone: 0.40,
                ..look(
                    0.66,
                    0.25,
                    round,
                    [0.062, 0.032, 0.012],
                    [0.128, 0.066, 0.024],
                    RUFF,
                )
            },
            // Without the yellow pigment the iris is blue. The shade is judged by eye.
            Self::WhiteTiger => Look {
                white: Vec3::new(0.060, 0.045, 0.040),
                zone: 0.40,
                ..look(
                    0.74,
                    0.22,
                    round,
                    [0.082, 0.128, 0.176],
                    [0.172, 0.232, 0.285],
                    RUFF,
                )
            },
            Self::Tiger => Look {
                white: Vec3::new(0.045, 0.030, 0.022),
                zone: 0.40,
                ..look(
                    0.74,
                    0.22,
                    round,
                    [0.135, 0.070, 0.022],
                    [0.205, 0.122, 0.042],
                    RUFF,
                )
            },
            Self::Leopard => Look {
                white: Vec3::new(0.045, 0.030, 0.022),
                zone: 0.40,
                ..look(
                    0.74,
                    0.19,
                    round,
                    [0.215, 0.165, 0.080],
                    [0.290, 0.265, 0.175],
                    RUFF,
                )
            },
            Self::HouseCat | Self::CatBlue | Self::CatGreen | Self::CatCopper => {
                let (inner, outer) = match self {
                    Self::CatBlue => ([0.105, 0.205, 0.400], [0.060, 0.140, 0.330]),
                    Self::CatGreen => ([0.200, 0.235, 0.085], [0.115, 0.215, 0.095]),
                    Self::CatCopper => ([0.430, 0.190, 0.040], [0.330, 0.115, 0.022]),
                    _ => ([0.260, 0.205, 0.050], [0.225, 0.230, 0.085]),
                };
                Look {
                white: Vec3::new(0.055, 0.036, 0.026),
                zone: 0.42,
                ..look(
                    0.78,
                    0.30,
                    [0.72, 1.24],
                    inner,
                    outer,
                    RUFF,
                )
            }
            }
            Self::Bobcat => Look {
                white: Vec3::new(0.045, 0.030, 0.022),
                zone: 0.40,
                ..look(
                    0.76,
                    0.28,
                    [0.80, 1.18],
                    [0.150, 0.112, 0.060],
                    [0.175, 0.150, 0.092],
                    RUFF,
                )
            },
            Self::Condor => Look {
                white: Vec3::new(0.20, 0.018, 0.012),
                ..look(
                    0.76,
                    0.37,
                    round,
                    [0.085, 0.012, 0.006],
                    [0.130, 0.018, 0.008],
                    RUFF,
                )
            },
            Self::Flamingo => look(
                0.78,
                0.24,
                round,
                [0.71, 0.59, 0.27],
                [0.64, 0.55, 0.30],
                RUFF,
            ),
            Self::Hummingbird => look(
                0.90,
                0.72,
                round,
                [0.022, 0.011, 0.008],
                [0.020, 0.010, 0.007],
                RUFF,
            ),
            Self::Macaw => look(
                0.78,
                0.38,
                round,
                [0.25, 0.26, 0.15],
                [0.37, 0.38, 0.20],
                [0.20, 0.19, 0.14],
            ),
            Self::Toucan => look(
                0.80,
                0.38,
                round,
                [0.030, 0.034, 0.018],
                [0.075, 0.086, 0.040],
                RUFF,
            ),
            Self::Owl => Look {
                dome: 1.06,
                white: DARK,
                ..look(
                    0.86,
                    0.42,
                    round,
                    [0.58, 0.300, 0.020],
                    [0.65, 0.375, 0.030],
                    RUFF,
                )
            },
            Self::Crow => Look {
                white: DARK,
                ..look(
                    0.80,
                    0.42,
                    round,
                    [0.0100, 0.0080, 0.0067],
                    [0.0140, 0.0110, 0.0093],
                    RUFF,
                )
            },
            // The birds of the sea, measured on photographs.
            Self::Rattlesnake => Look {
                dome: 1.20,
                zone: 0.10,
                white: Vec3::new(0.10, 0.075, 0.050),
                ..look(
                    0.92,
                    0.42,
                    [0.22, 1.95],
                    [0.150, 0.122, 0.082],
                    [0.062, 0.052, 0.038],
                    [0.10, 0.075, 0.05],
                )
            },
            Self::Python => Look {
                dome: 1.20,
                zone: 0.10,
                white: DARK,
                ..look(
                    0.92,
                    0.46,
                    [0.34, 1.70],
                    [0.190, 0.170, 0.135],
                    [0.085, 0.072, 0.055],
                    [0.10, 0.075, 0.05],
                )
            },
            Self::Cobra => Look {
                dome: 1.20,
                zone: 0.08,
                white: DARK,
                ..look(
                    0.92,
                    0.64,
                    round,
                    [0.036, 0.022, 0.012],
                    [0.020, 0.012, 0.007],
                    RUFF,
                )
            },
            Self::Garter => Look {
                dome: 1.20,
                zone: 0.09,
                white: DARK,
                ..look(
                    0.92,
                    0.62,
                    round,
                    [0.055, 0.040, 0.026],
                    [0.026, 0.019, 0.014],
                    RUFF,
                )
            },
            Self::Jumper => Look {
                dome: 1.10,
                zone: 0.30,
                white: DARK,
                ..look(
                    0.94,
                    0.36,
                    round,
                    [0.0015, 0.0060, 0.0045],
                    [0.0012, 0.0025, 0.0022],
                    [0.0008, 0.0009, 0.0010],
                )
            },
            Self::Ocellus => Look {
                dome: 1.10,
                white: DARK,
                ..look(
                    0.94,
                    0.70,
                    round,
                    [0.020, 0.012, 0.009],
                    [0.030, 0.017, 0.012],
                    RUFF,
                )
            },
            Self::Pearl => Look {
                dome: 1.10,
                white: DARK,
                ..look(
                    0.94,
                    0.30,
                    round,
                    [0.060, 0.050, 0.058],
                    [0.100, 0.085, 0.092],
                    [0.03, 0.02, 0.02],
                )
            },
            Self::Gull => Look {
                white: DARK,
                ..look(
                    0.631,
                    0.45,
                    round,
                    [0.128, 0.084, 0.038],
                    [0.160, 0.104, 0.047],
                    RUFF,
                )
            },
            Self::Pelican => Look {
                white: DARK,
                ..look(
                    0.663,
                    0.42,
                    round,
                    [0.183, 0.213, 0.281],
                    [0.230, 0.267, 0.353],
                    RUFF,
                )
            },
            Self::Cormorant => Look {
                white: DARK,
                ..look(
                    0.697,
                    0.21,
                    round,
                    [0.009, 0.150, 0.098],
                    [0.013, 0.200, 0.132],
                    RUFF,
                )
            },
            Self::Tern => Look {
                white: DARK,
                ..look(
                    0.741,
                    0.60,
                    round,
                    [0.020, 0.012, 0.009],
                    [0.021, 0.013, 0.010],
                    RUFF,
                )
            },
            Self::Frigatebird => Look {
                white: DARK,
                ..look(
                    0.719,
                    0.62,
                    round,
                    [0.026, 0.015, 0.010],
                    [0.028, 0.016, 0.011],
                    RUFF,
                )
            },
            Self::Hare => Look {
                white: Vec3::new(0.030, 0.018, 0.012),
                ..look(
                    0.92,
                    0.62,
                    round,
                    [0.014, 0.007, 0.004],
                    [0.032, 0.014, 0.007],
                    RUFF,
                )
            },
            Self::Squirrel => Look {
                white: DARK,
                ..look(
                    0.94,
                    0.70,
                    round,
                    [0.007, 0.004, 0.003],
                    [0.012, 0.006, 0.004],
                    RUFF,
                )
            },
            Self::Chicken => Look {
                white: DARK,
                ..look(0.55, 0.40, round, [0.560, 0.120, 0.012], [0.430, 0.070, 0.008], RUFF)
            },
            Self::Crane => Look {
                white: DARK,
                ..look(0.59, 0.42, round, [0.600, 0.140, 0.014], [0.450, 0.070, 0.010], RUFF)
            },
            Self::Goldfinch => Look {
                white: DARK,
                zone: 0.08,
                ..look(0.68, 0.47, round, [0.043, 0.023, 0.013], [0.016, 0.009, 0.007], RUFF)
            },
            Self::Roadrunner => Look {
                white: DARK,
                zone: 0.13,
                ..look(0.62, 0.44, round, [0.620, 0.480, 0.260], [0.120, 0.060, 0.026], RUFF)
            },
            Self::Komodo => Look {
                mirror: 0.08,
                white: DARK,
                zone: 0.50,
                ..look(0.62, 0.42, round, [0.420, 0.270, 0.080], [0.070, 0.036, 0.015], RUFF)
            },
            Self::Axolotl => Look {
                white: Vec3::new(0.020, 0.016, 0.018),
                zone: 0.62,
                ..look(0.95, 0.60, round, [0.012, 0.010, 0.012], [0.045, 0.040, 0.045], [0.30, 0.27, 0.26])
            },
            Self::Bullfrog => Look {
                mirror: 0.35,
                white: DARK,
                zone: 0.42,
                ..look(0.93, 0.50, [1.22, 0.86], [0.780, 0.500, 0.090], [0.200, 0.095, 0.020], RUFF)
            },
            Self::Toad => Look {
                mirror: 0.35,
                white: DARK,
                zone: 0.40,
                ..look(0.93, 0.42, [1.45, 0.66], [0.720, 0.420, 0.090], [0.300, 0.140, 0.030], RUFF)
            },
            Self::Tortoise => Look {
                white: DARK,
                zone: 0.52,
                ..look(0.68, 0.46, round, [0.260, 0.220, 0.070], [0.060, 0.050, 0.022], RUFF)
            },
            Self::Mallard | Self::Goose => Look {
                white: DARK,
                ..look(0.62, 0.45, round, [0.020, 0.011, 0.007], [0.013, 0.007, 0.004], RUFF)
            },
            Self::Turkey => Look {
                white: DARK,
                ..look(0.62, 0.45, round, [0.060, 0.028, 0.012], [0.040, 0.018, 0.008], RUFF)
            },
            Self::Hawk => Look {
                white: DARK,
                ..look(0.585, 0.46, round, [0.230, 0.092, 0.030], [0.170, 0.062, 0.018], RUFF)
            },
            Self::Eagle => Look {
                white: DARK,
                ..look(0.585, 0.44, round, [0.255, 0.115, 0.026], [0.200, 0.085, 0.020], RUFF)
            },
            Self::Hyena => Look {
                white: Vec3::new(0.012, 0.007, 0.005),
                zone: 0.44,
                ..look(0.72, 0.36, round, [0.0030, 0.0019, 0.0014], [0.0022, 0.0016, 0.0013], RUFF)
            },
            Self::Coyote => {
                let mut its = Self::Wolf.look();
                if let Hue::Cells(c) = &mut its.hue {
                    c.inner = Vec3::new(0.145, 0.080, 0.029);
                    c.outer = Vec3::new(0.105, 0.056, 0.021);
                    c.low = Some(Vec3::new(0.140, 0.068, 0.021));
                }
                its.open = 0.26;
                its
            }
            Self::Fox => Look {
                white: Vec3::new(0.045, 0.030, 0.022),
                zone: 0.44,
                ..look(
                    0.72,
                    0.30,
                    [0.42, 1.30],
                    [0.215, 0.130, 0.040],
                    [0.190, 0.092, 0.024],
                    RUFF,
                )
            },
            Self::FoxAmber => Look {
                white: Vec3::new(0.030, 0.018, 0.012),
                zone: 0.44,
                ..look(
                    0.74,
                    0.30,
                    [0.80, 0.98],
                    // Measured against the fur beside it: four fifths as bright in
                    // two photographs from the side, darker and redder in one from
                    // the front. This lies between them.
                    [0.280, 0.138, 0.052],
                    [0.215, 0.094, 0.030],
                    RUFF,
                )
            },
            Self::Vulture => Look {
                white: DARK,
                ..look(0.585, 0.44, round, [0.105, 0.088, 0.070], [0.085, 0.070, 0.056], RUFF)
            },
            // Nearly all that shows is cornea, and that is flat, as it does
            // little under water. The iris is so dark that no edge is seen.
            Self::Emperor => Look {
                white: DARK,
                dome: 1.5,
                ..look(
                    0.64,
                    0.34,
                    round,
                    [0.017, 0.010, 0.008],
                    [0.021, 0.013, 0.010],
                    RUFF,
                )
            },
            Self::King => Look {
                white: DARK,
                dome: 1.4,
                ..look(
                    0.603,
                    0.13,
                    round,
                    [0.050, 0.027, 0.015],
                    [0.064, 0.035, 0.019],
                    RUFF,
                )
            },
            Self::Jackass => Look {
                white: DARK,
                ..look(
                    0.628,
                    0.36,
                    round,
                    [0.024, 0.014, 0.011],
                    [0.031, 0.019, 0.013],
                    RUFF,
                )
            },
            Self::Ostrich => Look {
                white: DARK,
                ..look(
                    0.640,
                    0.46,
                    round,
                    [0.040, 0.019, 0.010],
                    [0.074, 0.034, 0.014],
                    RUFF,
                )
            },
            // Apes, measured on photographs: the white is dark too.
            Self::Gorilla => Look {
                dome: 1.18,
                white: Vec3::new(0.022, 0.012, 0.009),
                zone: 0.30,
                ..look(0.70, 0.36, round, [0.052, 0.026, 0.011], [0.026, 0.012, 0.006], [0.005, 0.003, 0.002])
            },
            Self::Chimpanzee => Look {
                dome: 1.18,
                white: Vec3::new(0.022, 0.012, 0.009),
                zone: 0.30,
                ..look(0.70, 0.36, round, [0.085, 0.034, 0.011], [0.044, 0.015, 0.006], [0.005, 0.003, 0.002])
            },
            Self::Orangutan => Look {
                dome: 1.18,
                white: Vec3::new(0.022, 0.012, 0.009),
                zone: 0.30,
                ..look(0.70, 0.36, round, [0.105, 0.045, 0.014], [0.055, 0.020, 0.008], [0.005, 0.003, 0.002])
            },
            Self::Gibbon => Look {
                dome: 1.18,
                white: Vec3::new(0.022, 0.012, 0.009),
                zone: 0.30,
                ..look(0.70, 0.42, round, [0.032, 0.017, 0.010], [0.020, 0.011, 0.007], [0.005, 0.003, 0.002])
            },
            Self::Mandrill => Look {
                dome: 1.18,
                white: Vec3::new(0.022, 0.012, 0.009),
                zone: 0.30,
                ..look(0.70, 0.32, round, [0.130, 0.068, 0.020], [0.085, 0.040, 0.013], [0.005, 0.003, 0.002])
            },
            Self::Macaque => Look {
                dome: 1.18,
                white: Vec3::new(0.022, 0.012, 0.009),
                zone: 0.30,
                ..look(0.70, 0.30, round, [0.092, 0.044, 0.015], [0.062, 0.028, 0.010], [0.005, 0.003, 0.002])
            },
            Self::Capuchin => Look {
                dome: 1.18,
                white: Vec3::new(0.022, 0.012, 0.009),
                zone: 0.30,
                ..look(0.70, 0.48, round, [0.026, 0.014, 0.009], [0.017, 0.010, 0.007], [0.005, 0.003, 0.002])
            },
            Self::SeaLion => Look {
                dome: 1.30,
                drop: [-std::f32::consts::FRAC_PI_2, 0.30],
                ..look(
                    0.90,
                    0.50,
                    [0.80, 1.12],
                    [0.020, 0.0098, 0.0070],
                    [0.036, 0.0160, 0.0108],
                    [0.012, 0.008, 0.006],
                )
            },
            Self::Seal => Look {
                dome: 1.30,
                drop: [-std::f32::consts::FRAC_PI_2, 0.22],
                ..look(
                    0.90,
                    0.52,
                    [0.86, 1.10],
                    [0.014, 0.0070, 0.0054],
                    [0.026, 0.0112, 0.0080],
                    [0.009, 0.006, 0.005],
                )
            },
            Self::SeaOtter => Look {
                dome: 1.25,
                ..look(
                    0.84,
                    0.42,
                    [1.25, 0.80],
                    [0.012, 0.007, 0.005],
                    [0.018, 0.010, 0.007],
                    [0.008, 0.005, 0.004],
                )
            },
            Self::Garibaldi => Look {
                dome: 1.35,
                drop: [0.0, 0.24],
                white: Vec3::new(0.75, 0.25, 0.02),
                ..look(
                    0.90,
                    0.47,
                    round,
                    [0.22, 0.26, 0.34],
                    [0.08, 0.10, 0.15],
                    [0.90, 0.88, 0.76],
                )
            },
            Self::Salmon => Look {
                dome: 1.35,
                drop: [0.0, 0.20],
                white: Vec3::new(0.22, 0.20, 0.12),
                ..look(
                    0.88,
                    0.42,
                    round,
                    [0.80, 0.70, 0.42],
                    [0.20, 0.18, 0.13],
                    [0.90, 0.78, 0.44],
                )
                .foil([0.74, 0.70, 0.58], 0.30)
            },
            // Dark, flecked with gold, a thin bright ring round the pupil.
            Self::Trout => Look {
                dome: 1.35,
                drop: [0.0, 0.34],
                zone: -0.02,
                white: Vec3::new(0.07, 0.06, 0.03),
                ..look(
                    0.90,
                    0.52,
                    round,
                    [0.58, 0.40, 0.13],
                    [0.030, 0.032, 0.022],
                    [0.70, 0.50, 0.17],
                )
                .foil([0.42, 0.33, 0.12], 0.42)
            },
            // A small pupil in a bright ring, the rest grey and dull gold.
            Self::Carp => Look {
                dome: 1.35,
                drop: [0.0, 0.12],
                zone: 0.06,
                white: Vec3::new(0.30, 0.25, 0.15),
                ..look(
                    0.90,
                    0.40,
                    round,
                    [0.86, 0.80, 0.58],
                    [0.105, 0.085, 0.050],
                    [0.20, 0.16, 0.08],
                )
                .foil([0.30, 0.25, 0.15], 0.10)
            },
            Self::Parrotfish => Look {
                dome: 1.35,
                drop: [0.0, 0.10],
                zone: 0.04,
                white: Vec3::new(0.40, 0.12, 0.10),
                ..look(
                    0.90,
                    0.42,
                    round,
                    [0.66, 0.42, 0.11],
                    [0.42, 0.095, 0.022],
                    [0.80, 0.62, 0.25],
                )
                .foil([0.50, 0.20, 0.06], 0.42)
            },
            Self::Wrasse => Look {
                dome: 1.35,
                drop: [0.0, 0.08],
                zone: 0.17,
                white: Vec3::new(0.03, 0.16, 0.13),
                ..look(
                    0.92,
                    0.40,
                    round,
                    [0.66, 0.24, 0.12],
                    [0.022, 0.125, 0.100],
                    [0.05, 0.30, 0.22],
                )
                .foil([0.045, 0.200, 0.150], 0.22)
            },
            Self::Tuna => Look {
                dome: 1.42,
                drop: [0.0, 0.10],
                zone: -0.03,
                white: Vec3::new(0.045, 0.050, 0.055),
                ..look(
                    0.90,
                    0.62,
                    round,
                    [0.20, 0.20, 0.18],
                    [0.040, 0.047, 0.055],
                    [0.38, 0.38, 0.36],
                )
                .foil([0.20, 0.21, 0.20], 0.45)
            },
            Self::Rockfish => Look {
                dome: 1.35,
                drop: [0.0, 0.12],
                zone: -0.02,
                white: Vec3::new(0.12, 0.05, 0.03),
                ..look(
                    0.92,
                    0.54,
                    round,
                    [0.72, 0.200, 0.045],
                    [0.10, 0.018, 0.010],
                    [0.95, 0.50, 0.20],
                )
                .foil([0.46, 0.115, 0.040], 0.34)
            },
            Self::Lingcod => Look {
                dome: 1.35,
                drop: [0.0, 0.10],
                zone: -0.02,
                white: Vec3::new(0.12, 0.10, 0.05),
                ..look(
                    0.92,
                    0.58,
                    round,
                    [0.50, 0.310, 0.070],
                    [0.110, 0.066, 0.026],
                    [0.72, 0.56, 0.18],
                )
                .foil([0.34, 0.210, 0.055], 0.36)
            },
            Self::BlueRockfish => Look {
                dome: 1.35,
                drop: [0.0, 0.10],
                zone: -0.02,
                white: Vec3::new(0.06, 0.06, 0.06),
                ..look(
                    0.92,
                    0.62,
                    round,
                    [0.150, 0.130, 0.090],
                    [0.040, 0.036, 0.032],
                    [0.34, 0.29, 0.19],
                )
                .foil([0.130, 0.115, 0.085], 0.34)
            },
            Self::ReefDark => Look {
                dome: 1.35,
                drop: [0.0, 0.08],
                zone: -0.04,
                white: Vec3::new(0.04, 0.035, 0.035),
                ..look(
                    0.92,
                    0.60,
                    round,
                    [0.026, 0.018, 0.022],
                    [0.012, 0.009, 0.012],
                    [0.045, 0.030, 0.028],
                )
                .foil([0.020, 0.014, 0.018], 0.30)
            },
            Self::Porcupine => Look {
                dome: 1.35,
                drop: [0.0, 0.06],
                zone: 0.02,
                white: Vec3::new(0.26, 0.22, 0.08),
                milk: Vec3::new(0.020, 0.095, 0.080),
                ..look(
                    0.92,
                    0.76,
                    round,
                    [0.42, 0.34, 0.14],
                    [0.24, 0.19, 0.06],
                    [0.48, 0.40, 0.18],
                )
                .foil([0.36, 0.40, 0.20], 0.40)
            },
            Self::Jack => Look {
                dome: 1.38,
                drop: [0.0, 0.10],
                zone: 0.02,
                white: Vec3::new(0.16, 0.13, 0.07),
                ..look(
                    0.92,
                    0.52,
                    round,
                    [0.70, 0.46, 0.06],
                    [0.085, 0.060, 0.030],
                    [0.86, 0.66, 0.16],
                )
                .foil([0.17, 0.12, 0.05], 0.45)
            },
            Self::Dorado => Look {
                dome: 1.4,
                drop: [0.0, 0.06],
                zone: 0.0,
                white: Vec3::new(0.05, 0.06, 0.05),
                ..look(
                    0.92,
                    0.66,
                    round,
                    [0.16, 0.13, 0.06],
                    [0.045, 0.045, 0.030],
                    [0.34, 0.27, 0.11],
                )
                .foil([0.10, 0.09, 0.05], 0.35)
            },
            Self::ReefGold => Look {
                dome: 1.35,
                drop: [0.0, 0.08],
                zone: 0.02,
                white: Vec3::new(0.30, 0.22, 0.04),
                ..look(
                    0.92,
                    0.62,
                    round,
                    [0.78, 0.46, 0.05],
                    [0.42, 0.20, 0.020],
                    [0.78, 0.44, 0.06],
                )
                .foil([0.66, 0.36, 0.040], 0.45)
            },
            Self::Silverside => Look {
                dome: 1.38,
                drop: [0.0, 0.10],
                zone: 0.02,
                white: Vec3::new(0.20, 0.17, 0.15),
                ..look(
                    0.92,
                    0.60,
                    round,
                    [0.70, 0.56, 0.48],
                    [0.26, 0.20, 0.17],
                    [0.72, 0.58, 0.48],
                )
                .foil([0.56, 0.47, 0.41], 0.50)
            },
            Self::Anchovy => Look {
                dome: 1.38,
                drop: [0.0, 0.0],
                zone: 0.02,
                white: Vec3::new(0.16, 0.16, 0.17),
                ..look(
                    0.92,
                    0.56,
                    round,
                    [0.86, 0.82, 0.76],
                    [0.17, 0.19, 0.24],
                    [0.84, 0.80, 0.74],
                )
                .foil([0.60, 0.60, 0.62], 0.55)
            },
            Self::Angler => Look {
                dome: 1.20,
                lens: true,
                milk: Vec3::new(0.070, 0.090, 0.190),
                mirror: 0.06,
                zone: 0.30,
                white: Vec3::new(0.16, 0.13, 0.24),
                ..look(
                    0.90,
                    0.44,
                    round,
                    [0.060, 0.050, 0.120],
                    [0.17, 0.14, 0.26],
                    [0.33, 0.29, 0.46],
                )
                .foil([0.45, 0.42, 0.70], 0.30)
            },
            Self::Halibut => Look {
                veil: 0.34,
                dome: 1.08,
                zone: 0.05,
                aside: [0.16, -0.14],
                white: Vec3::new(0.17, 0.155, 0.090),
                ..look(
                    0.92,
                    0.56,
 [1.10, 0.86],
 [0.40, 0.33, 0.17],
 [0.070, 0.054, 0.028],
 [0.16, 0.145, 0.085],
                )
                .dots([0.22, 0.20, 0.120], 0.40)
            },
            // A bar bent up at its ends.
            Self::Octopus => Look {
                mirror: 0.20,
                lens: true,
                veil: 0.30,
                dome: 1.35,
                zone: 0.16,
                white: Vec3::new(0.70, 0.62, 0.55),
                ..look(
                    0.75,
                    0.34,
                    [1.80, 0.70],
                    [0.74, 0.46, 0.22],
                    [0.40, 0.095, 0.035],
                    [0.78, 0.66, 0.55],
                )
                .dots([0.76, 0.62, 0.50], 0.58)
            },
            Self::Kraken => Look {
                mirror: 0.45,
                lens: true,
                veil: 0.22,
                dome: 1.35,
                zone: 0.10,
                white: Vec3::new(0.10, 0.045, 0.035),
                ..look(
                    0.88,
                    0.30,
                    [1.75, 0.62],
                    [0.90, 0.42, 0.060],
                    [0.16, 0.030, 0.012],
                    [0.95, 0.62, 0.16],
                )
                .pearl([0.72, 0.30, 0.035], 0.90)
                .folds(0.6)
            },
            Self::Squid => Look {
                mirror: 0.50,
                lens: true,
                bite: [0.30, 0.11],
                aside: [-0.20, 0.19],
                dome: 1.22,
                drop: [-0.16, 0.50],
                zone: 0.03,
                white: Vec3::new(0.50, 0.53, 0.58),
                ..look(
                    0.985,
                    0.29,
                    [0.94, 1.16],
                    [0.13, 0.15, 0.21],
                    [0.075, 0.095, 0.16],
                    [0.16, 0.18, 0.25],
                )
                .pearl([0.70, 0.76, 0.90], 0.66)
                .folds(1.0)
            },
            Self::Sheephead => Look {
                dome: 1.38,
                drop: [0.0, 0.08],
                zone: -0.02,
                white: Vec3::new(0.34, 0.045, 0.045),
                ..look(
                    0.90,
                    0.50,
                    round,
                    [0.36, 0.085, 0.060],
                    [0.20, 0.018, 0.018],
                    [0.58, 0.28, 0.14],
                )
                .foil([0.17, 0.018, 0.020], 0.40)
            },
            Self::Piranha => Look {
                dome: 1.36,
                drop: [0.0, 0.0],
                zone: 0.03,
                white: Vec3::new(0.40, 0.38, 0.30),
                ..look(
                    0.92,
                    0.42,
                    round,
                    [0.60, 0.43, 0.06],
                    [0.17, 0.155, 0.12],
                    [0.16, 0.13, 0.09],
                )
                .foil([0.25, 0.23, 0.18], 0.40)
            },
            Self::Moray => Look {
                dome: 1.36,
                drop: [0.0, 0.0],
                zone: 0.03,
                white: Vec3::new(0.13, 0.25, 0.46),
                ..look(
                    0.80,
                    0.44,
                    round,
                    [0.74, 0.58, 0.26],
                    [0.085, 0.170, 0.36],
                    [0.70, 0.64, 0.42],
                )
                .foil([0.46, 0.40, 0.24], 0.30)
            },
            Self::LeopardShark => Look {
                dome: 1.35,
                white: Vec3::new(0.42, 0.42, 0.36),
                ..look(
                    0.86,
                    0.40,
                    [1.35, 0.44],
                    [0.092, 0.096, 0.074],
                    [0.058, 0.060, 0.048],
                    [0.21, 0.215, 0.18],
                )
            },
            // Cream and silver round a slit.
            Self::ReefShark => Look {
                dome: 1.30,
                white: Vec3::new(0.50, 0.48, 0.42),
                ..look(
                    0.88,
                    0.44,
                    [0.26, 1.20],
                    [0.250, 0.222, 0.145],
                    [0.130, 0.118, 0.080],
                    [0.300, 0.275, 0.190],
                )
            },
            // A pale, silvery iris round a tall pupil.
            Self::Hammerhead => Look {
                dome: 1.35,
                white: Vec3::new(0.30, 0.28, 0.23),
                ..look(
                    0.88,
                    0.52,
                    round,
                    [0.165, 0.155, 0.122],
                    [0.070, 0.065, 0.050],
                    [0.240, 0.225, 0.180],
                )
            },
            Self::Manta => Look {
                dome: 1.35,
                white: Vec3::new(0.030, 0.030, 0.033),
                ..look(
                    0.88,
                    0.58,
                    round,
                    [0.016, 0.014, 0.012],
                    [0.012, 0.012, 0.013],
                    [0.090, 0.100, 0.110],
                )
            },
            Self::BatRay => Look {
                dome: 1.35,
                veil: 0.62,
                fringe: 0.35,
                white: Vec3::new(0.034, 0.029, 0.024),
                ..look(
                    0.88,
                    0.50,
                    [1.30, 0.95],
                    [0.034, 0.024, 0.013],
                    [0.018, 0.013, 0.009],
                    [0.085, 0.060, 0.028],
                )
            },
            Self::Turtle => Look {
                dome: 1.40,
                white: DARK,
                ..look(
                    0.80,
                    0.46,
                    round,
                    [0.012, 0.0085, 0.007],
                    [0.008, 0.0055, 0.0045],
                    [0.045, 0.048, 0.045],
                )
            },
            // Black to the lids; a paler thread where the iris ends.
            Self::WhiteShark => Look {
                dome: 1.30,
                white: Vec3::new(0.012, 0.011, 0.011),
                ..look(
                    0.92,
                    0.58,
                    [0.96, 1.05],
                    [0.005, 0.006, 0.008],
                    [0.006, 0.008, 0.011],
                    [0.020, 0.023, 0.027],
                )
            },
            Self::GoblinShark => Look {
                dome: 1.34,
                white: Vec3::new(0.10, 0.13, 0.17),
                ..look(
                    0.88,
                    0.60,
                    round,
                    [0.014, 0.013, 0.012],
                    [0.013, 0.015, 0.019],
                    [0.120, 0.170, 0.230],
                )
            },
            Self::WhaleShark => Look {
                dome: 1.32,
                white: Vec3::new(0.030, 0.028, 0.027),
                ..look(
                    0.90,
                    0.50,
                    round,
                    [0.028, 0.023, 0.018],
                    [0.017, 0.014, 0.012],
                    [0.060, 0.057, 0.052],
                )
            },
            Self::Manatee => Look {
                dome: 1.30,
                white: Vec3::new(0.050, 0.034, 0.028),
                ..look(
                    0.84,
                    0.44,
                    round,
                    [0.040, 0.021, 0.013],
                    [0.026, 0.014, 0.010],
                    [0.010, 0.007, 0.006],
                )
            },
            Self::Orca | Self::Dolphin | Self::BlueWhale | Self::SpermWhale => {
                let (inner, outer) = match self {
                    Self::Orca => ([0.050, 0.022, 0.013], [0.032, 0.015, 0.010]),
                    Self::Dolphin => ([0.075, 0.034, 0.019], [0.048, 0.022, 0.013]),
                    Self::BlueWhale => ([0.065, 0.034, 0.022], [0.045, 0.024, 0.016]),
                    _ => ([0.040, 0.021, 0.014], [0.028, 0.015, 0.011]),
                };
                Look {
                    dome: 1.45,
                    veil: 0.66,
                    white: Vec3::new(0.15, 0.10, 0.085),
                    ..look(0.80, 0.50, [1.45, 0.92], inner, outer, RUFF)
                }
            }
        }
    }
}

/// How the iris gets its colour.
enum Hue {
    Melanin(Pigment, Pigment),
    Cells(Cells),
}

/// What sets one kind of eye apart.
struct Look {
    /// Share of the globe that is cornea.
    clear: f32,
    /// Radius of the cornea over that of its rim: 1 is half a ball. Eyes that
    /// see under water have flat ones.
    dome: f32,
    /// Pupil radius as a share of the cornea, and its form.
    open: f32,
    shape: [f32; 2],
    drop: [f32; 2],
    /// A tongue of iris that reaches into it, which way and how far, and how
    /// far the pupil lies aside, to the nose and up.
    bite: [f32; 2],
    aside: [f32; 2],
    veil: f32,
    fringe: f32,
    /// How much of its light the iris mirrors as foil does: what shines in the
    /// eye of a fish, a crocodile or a snake.
    mirror: f32,
    /// Whether the ball of the lens is seen in the pupil, as under water.
    lens: bool,
    /// What a clouded lens scatters back; none for a clear one.
    milk: Vec3,
    /// How far out the colour round the pupil reaches.
    zone: f32,
    hue: Hue,
    white: Vec3,
}

fn cells_fold(hue: &Hue) -> bool {
    matches!(hue, Hue::Cells(c) if c.folds > 0.0)
}

impl Look {
    /// With skin of this crystal under dots over a share of it, not fibres.
    fn dots(mut self, colour: [f32; 3], share: f32) -> Self {
        if let Hue::Cells(c) = &mut self.hue {
            (c.foil, c.dots) = (colour.into(), share);
        }
        self
    }

    /// With smooth folds of this crystal, not fibres.
    fn pearl(mut self, colour: [f32; 3], share: f32) -> Self {
        if let Hue::Cells(c) = &mut self.hue {
            (c.foil, c.pearl) = (colour.into(), share);
        }
        self
    }

    /// With that crystal in folds this high, in millimetres.
    fn folds(mut self, high: f32) -> Self {
        if let Hue::Cells(c) = &mut self.hue {
            c.folds = high;
        }
        self
    }

    /// With bare crystal of this colour over a share of the iris.
    fn foil(mut self, colour: [f32; 3], share: f32) -> Self {
        if let Hue::Cells(c) = &mut self.hue {
            (c.foil, c.bare) = (colour.into(), share);
        }
        self
    }
}

impl AnimalEye {
    pub const fn is_cat(self) -> bool {
        matches!(
            self,
            Self::Puma | Self::Lion | Self::Lioness | Self::Tiger | Self::WhiteTiger | Self::Leopard | Self::Bobcat | Self::HouseCat | Self::CatBlue | Self::CatGreen | Self::CatCopper | Self::Lynx
        )
    }

    /// Its colour from afar, for a plain ball in place of the grown eye:
    /// `out` from the line it looks along, 1 at the rim of the clear front,
    /// and `turn` round from the side of the nose.
    #[must_use]
    pub fn glance(self, out: f32, turn: f32) -> Vec3 {
        let look = self.look();
        if out > 1.0 {
            return look.white;
        }
        let [x, y] = look.shape;
        if (out * turn.cos() / x).hypot(out * turn.sin() / y) < look.open {
            return Vec3::splat(0.002);
        }
        match look.hue {
            Hue::Melanin(..) => Vec3::new(0.030, 0.018, 0.012),
            Hue::Cells(c) if out > 0.93 => c.rim,
            Hue::Cells(c) => c.inner.lerp(
                c.outer,
                ((out - look.open) / (0.9 - look.open)).clamp(0.0, 1.0),
            ),
        }
    }
}

impl EyeRecipe {
    /// An animal's eye in daylight. Its `+X` is towards the nose.
    #[must_use]
    pub fn animal(who: AnimalEye, seed: u32) -> Self {
        let look = who.look();
        let man = EyeAnatomy::default();
        let limbus_radius = look.clear * man.globe_radius;
        let anatomy = EyeAnatomy {
            limbus_radius,
            cornea_radius: limbus_radius * look.dome,
            iris_root_depth: if cells_fold(&look.hue) { 0.12 } else { 0.9 },
            pupil_radius: look.open * limbus_radius,
            pupil_shape: look.shape,
            pupil_drop: look.drop,
            pupil_bite: look.bite,
            veil: look.veil,
            fringe: look.fringe,
            ..man
        };
        let sclera = ScleraRecipe {
            tint: look.white,
            seed: seed ^ 0xa11,
            ..ScleraRecipe::default()
        };
        let (inner, outer, cells) = match look.hue {
            Hue::Melanin(a, b) => (a, b, None),
            Hue::Cells(c) => (Pigment::new(2.0, 1.0), Pigment::new(2.0, 1.0), Some(c)),
        };
        let skin = cells.is_some_and(|c| c.smooth());
        let iris = IrisRecipe {
            arcus: 0.0,
            inner,
            outer,
            cells,
            collarette: look.zone,
            fibres: if skin { 0 } else { 3400 },
            crypts: if cells.is_some() { 0 } else { 6 },
            furrows: if skin { 0 } else { 5 },
            freckles: 0,
            root_ring: 1.0,
            // A cat's is smooth as velvet.
            relief: if who.is_cat() || skin { 0.30 } else { 0.8 },
            seed,
        };
        Self {
            anatomy,
            iris,
            sclera,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_horse_sees_the_horizon_and_a_lynx_the_tree() {
        let up = std::f32::consts::FRAC_PI_2;
        let horse = EyeRecipe::animal(AnimalEye::Horse, 1).anatomy;
        assert!(horse.pupil_edge(0.0) > 1.8 * horse.pupil_edge(up));
        assert!(horse.pupil_edge(0.0) < horse.iris_radius());
        let lynx = EyeRecipe::animal(AnimalEye::Lynx, 1).anatomy;
        assert!(lynx.pupil_edge(up) > 1.5 * lynx.pupil_edge(0.0));
        assert!(
            (EyeAnatomy::default().pupil_edge(0.7) - EyeAnatomy::default().pupil_radius).abs()
                < 1e-6
        );
    }

    #[test]
    fn a_whale_shuts_its_pupil_to_a_smile() {
        let up = std::f32::consts::FRAC_PI_2;
        let orca = EyeRecipe::animal(AnimalEye::Orca, 1).anatomy;
        let (a, b) = (orca.pupil_edge(0.0), orca.pupil_edge(up));
        assert!(!orca.is_open(0.0, 0.0), "covered in the middle");
        assert!(orca.is_open(0.8 * b, -up), "open below");
        assert!(
            orca.is_open(0.93 * a, 0.0) && orca.is_open(0.93 * a, 2.0 * up),
            "and at both ends"
        );
        // No seam where the flap meets the rest of the iris.
        let (low, high) = (orca.iris_rho(0.999 * b, up), orca.iris_rho(1.001 * b, up));
        assert!((low - high).abs() < 0.01 && low > 0.2, "{low} {high}");
    }

    #[test]
    fn a_fish_has_a_gap_towards_its_nose() {
        let fish = EyeRecipe::animal(AnimalEye::Garibaldi, 1).anatomy;
        assert!(fish.pupil_edge(0.0) > 1.2 * fish.pupil_edge(std::f32::consts::PI));
    }
}
