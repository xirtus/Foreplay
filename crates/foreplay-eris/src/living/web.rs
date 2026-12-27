//! The food web of a kind of country, in the numbers of real life.
//!
//! [`Nature`](crate::living::life::Nature) says how one kind of animal lives and what
//! it dares to hunt. A [`Web`] says who belongs together: how many live on a hundred
//! square kilometres, what each needs in a day, and what it is made of. From that
//! follows who can live there at all ([`Web::ledger`]) and how many a map gets
//! ([`Web::cast`]).
//!
//! The numbers are those of the wild and stay so. A game's map is far smaller and
//! fuller than the wild; what makes up for it is one rule in one place, `cast`.
//!
//! To add a country: a `static` like [`FOREST`], with a source for each number, or
//! the word "guess".

use crate::living::life::Species;

/// Where a mouthful comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Food {
    /// Killed or found dead.
    Of(Species),
    /// Mice and voles, which are counted by place.
    Mice,
    Fish,
    /// Grass, leaves, berries, seeds.
    Plants,
    /// Insects, eggs, frogs, what falls from tables: never short here.
    Bits,
}

#[derive(Clone, Copy, Debug)]
pub struct Member {
    pub species: Species,
    /// How many live on 100 square kilometres.
    pub per_100_km2: f32,
    /// What one eats in a day, in kilograms.
    pub kg_day: f32,
    /// Shares of that by weight. They add up to 1.
    pub eats: &'static [(Food, f32)],
    /// How many a year die or can be eaten for each one that is alive, with numbers
    /// staying as they are.
    pub yields: f32,
    /// Comes to what others killed or what died by itself.
    pub cleans: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Web {
    pub name: &'static str,
    /// Kilograms of mice and voles that 100 square kilometres give in a year.
    pub mice_kg: f32,
    pub members: &'static [Member],
}

/// How much of a year's prey is asked for, and how much there is.
#[derive(Clone, Copy, Debug)]
pub struct Account {
    pub food: Food,
    /// Kilograms a year on 100 square kilometres.
    pub asked: f32,
    pub there: f32,
}

/// The part of a body that somebody eats in the end.
const MEAT: f32 = 0.75;

impl Web {
    pub fn member(&self, s: Species) -> Option<&Member> {
        self.members.iter().find(|m| m.species == s)
    }

    /// Everybody who eats `s`, the hungriest for it first.
    pub fn eaters(&self, s: Species) -> Vec<(Species, f32)> {
        let mut all: Vec<(Species, f32)> = self
            .members
            .iter()
            .filter_map(|m| {
                let part = m.eats.iter().find(|e| e.0 == Food::Of(s))?.1;
                Some((m.species, m.per_100_km2 * m.kg_day * 365.0 * part))
            })
            .collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all
    }

    /// Those who clean up the dead.
    pub fn cleaners(&self) -> impl Iterator<Item = Species> + '_ {
        self.members.iter().filter(|m| m.cleans).map(|m| m.species)
    }

    /// For every kind that is eaten, and for mice: what is asked of it and what it gives.
    pub fn ledger(&self) -> Vec<Account> {
        let asked = |food: Food| -> f32 {
            let of = |m: &Member| m.eats.iter().find(|e| e.0 == food).map_or(0.0, |e| e.1);
            self.members
                .iter()
                .map(|m| m.per_100_km2 * m.kg_day * 365.0 * of(m))
                .sum()
        };
        let mut all = vec![Account {
            food: Food::Mice,
            asked: asked(Food::Mice),
            there: self.mice_kg,
        }];
        for m in self.members {
            let food = Food::Of(m.species);
            let asked = asked(food);
            if asked > 0.0 {
                all.push(Account {
                    food,
                    asked,
                    there: m.per_100_km2 * m.yields * m.species.nature().mass * MEAT,
                });
            }
        }
        all
    }

    /// How many of each kind a map of `km2` gets.
    ///
    /// The wild has a thousand hares to a wolf, and no map can show or feed that. So a
    /// map gets the square root of what lives on 100 square kilometres: the order
    /// stays, the steps between are smaller, and the rare are still there. Half the
    /// land carries half of them. Whoever would be less than a third of an animal is
    /// not there.
    pub fn cast(&self, km2: f32) -> [u32; Species::ALL.len()] {
        let mut all = [0; Species::ALL.len()];
        for m in self.members {
            let n = m.per_100_km2.sqrt() * km2 / CROWDED;
            all[m.species as usize] = if n < 0.33 {
                0
            } else {
                n.round().max(1.0) as u32
            };
        }
        all
    }
}

/// Square kilometres of a map that carry the square root of what 100 carry in life.
/// About what the country round one of our towns is.
pub const CROWDED: f32 = 16.0;

const fn of(species: Species, per_100_km2: f32, kg_day: f32) -> Member {
    Member {
        species,
        per_100_km2,
        kg_day,
        eats: &[(Food::Plants, 1.0)],
        yields: 0.3,
        cleans: false,
    }
}

/// The mixed forest of North America, where the white-tailed deer lives. Rabbits and
/// hares count as one kind; here they are snowshoe hares.
///
/// Sources, by letter:
/// K: Kluane project, chapters 9 and 13 (Krebs and others, 2001). Squirrels 1.5 to 2.8
///    a hectare in spruce. Coyotes 1.4 to 9 and lynx 2.3 to 17 on 100 km2, with the
///    hares. A coyote needs 0.9 hares a day, a lynx 0.4 and takes up to 1.6.
/// V: Greater Voyageurs, Minnesota (PMC11570190). About 56 to 60 wolves on 1000 km2,
///    2.3 kg a day, 1.7 to 5 deer on a square kilometre.
/// M: mountain lions in Mendocino, California. 0.68 on 100 km2 with their young, 5.8 kg
///    of prey killed for each day, of which bears and birds get a part.
/// O: Ohio's bobcat plan. 11 to 18 bobcats, 4 to 27 elsewhere; rabbit and deer first.
/// E: elk in old forest of the Olympic peninsula, 11 to 16 on a square kilometre, the
///    most anywhere. US Forest Service FEIS for weight and for who hunts them.
/// A: red fox, Adirondack centre, SUNY ESF: 0.5 kg a day, 60 on 100 km2 of farmland.
/// Y: black bears, US Geological Survey: 6 to 12, and 20 in northern Yellowstone.
/// B: bison and the wolves of Yellowstone's northern range, National Park Service: some
///    3500 bison there; 1.6% of what wolves kill in winter and 5% of what they eat.
/// G: golden eagle: 230 to 250 g a day, hares and rabbits first, carrion in winter.
pub static FOREST: Web = Web {
    name: "forest",
    // Guess: ten a hectare, twenty grams each, five generations a year.
    mice_kg: 10_000.0,
    members: &[
        Member {
            // V
            yields: 0.35,
            ..of(Species::Deer, 300.0, 2.0)
        },
        Member {
            // Far below E, as in most forests: guess.
            yields: 0.2,
            ..of(Species::Elk, 60.0, 6.0)
        },
        Member {
            // Between the years of many and of few. Up to four litters of three to
            // five; most of them are eaten in their first summer. Yield: guess.
            yields: 1.6,
            ..of(Species::Rabbit, 5000.0, 0.13)
        },
        Member {
            // K, for half the land being spruce. Two or three young a year, one in
            // four sees the spring.
            yields: 0.9,
            ..of(Species::Squirrel, 9000.0, 0.03)
        },
        Member {
            // Guess.
            eats: &[(Food::Plants, 0.5), (Food::Bits, 0.45), (Food::Mice, 0.05)],
            yields: 0.6,
            cleans: true,
            ..of(Species::Raccoon, 90.0, 0.4)
        },
        Member {
            // V
            eats: &[
                (Food::Of(Species::Deer), 0.55),
                (Food::Of(Species::Elk), 0.28),
                (Food::Of(Species::Bison), 0.05),
                (Food::Of(Species::Rabbit), 0.05),
                (Food::Of(Species::Raccoon), 0.02),
                (Food::Bits, 0.05),
            ],
            cleans: true,
            ..of(Species::Wolf, 5.0, 2.3)
        },
        Member {
            // M
            eats: &[
                (Food::Of(Species::Deer), 0.73),
                (Food::Of(Species::Elk), 0.2),
                (Food::Of(Species::Raccoon), 0.07),
            ],
            ..of(Species::Puma, 0.7, 4.0)
        },
        Member {
            // K
            eats: &[
                (Food::Of(Species::Rabbit), 0.5),
                (Food::Of(Species::Deer), 0.2),
                (Food::Mice, 0.12),
                (Food::Of(Species::Squirrel), 0.05),
                (Food::Plants, 0.08),
                (Food::Bits, 0.05),
            ],
            cleans: true,
            ..of(Species::Coyote, 5.0, 1.0)
        },
        Member {
            // A, and far fewer in deep forest with coyotes: guess.
            eats: &[
                (Food::Mice, 0.4),
                (Food::Of(Species::Rabbit), 0.25),
                (Food::Of(Species::Squirrel), 0.05),
                (Food::Plants, 0.2),
                (Food::Bits, 0.1),
            ],
            yields: 0.7,
            cleans: true,
            ..of(Species::Fox, 15.0, 0.5)
        },
        Member {
            // K
            eats: &[
                (Food::Of(Species::Rabbit), 0.8),
                (Food::Of(Species::Squirrel), 0.15),
                (Food::Mice, 0.05),
            ],
            ..of(Species::Lynx, 4.0, 0.9)
        },
        Member {
            // O. Fewer here, beside the lynx: guess.
            eats: &[
                (Food::Of(Species::Rabbit), 0.5),
                (Food::Of(Species::Deer), 0.2),
                (Food::Of(Species::Squirrel), 0.15),
                (Food::Mice, 0.15),
            ],
            ..of(Species::Bobcat, 4.0, 0.7)
        },
        Member {
            // Y
            eats: &[
                (Food::Plants, 0.75),
                (Food::Bits, 0.12),
                (Food::Fish, 0.07),
                (Food::Of(Species::Deer), 0.04),
                (Food::Of(Species::Elk), 0.02),
            ],
            cleans: true,
            ..of(Species::Bear, 9.0, 6.0)
        },
        Member {
            // G; how many there are over forest is a guess.
            eats: &[
                (Food::Of(Species::Rabbit), 0.6),
                (Food::Of(Species::Squirrel), 0.15),
                (Food::Of(Species::Deer), 0.15),
                (Food::Mice, 0.05),
                (Food::Of(Species::Fox), 0.05),
            ],
            cleans: true,
            ..of(Species::Eagle, 1.5, 0.24)
        },
        // The rest are guesses from what they weigh.
        Member {
            eats: &[
                (Food::Mice, 0.55),
                (Food::Of(Species::Squirrel), 0.25),
                (Food::Of(Species::Rabbit), 0.2),
            ],
            ..of(Species::Hawk, 10.0, 0.13)
        },
        Member {
            // In life a great horned owl takes many hares too. Our towns' owls live on
            // mice alone, and die out with them, so here they do the same.
            eats: &[(Food::Mice, 1.0)],
            ..of(Species::Owl, 10.0, 0.15)
        },
        Member {
            eats: &[(Food::Plants, 0.45), (Food::Bits, 0.5), (Food::Mice, 0.05)],
            cleans: true,
            ..of(Species::Crow, 80.0, 0.09)
        },
        Member {
            eats: &[
                (Food::Of(Species::Deer), 0.4),
                (Food::Of(Species::Raccoon), 0.1),
                (Food::Of(Species::Rabbit), 0.2),
                (Food::Bits, 0.3),
            ],
            cleans: true,
            ..of(Species::Vulture, 8.0, 0.14)
        },
        Member {
            // Far below B, as there are few meadows here: guess.
            yields: 0.12,
            ..of(Species::Bison, 12.0, 11.0)
        },
    ],
};

/// The wet woods and slow water of the American south, where the alligator lives.
///
/// Sources, by letter; O as for [`FOREST`]:
/// H: hogs gone wild, extension.org: commonly 1 to 3 on a square kilometre, up to 111;
///    one or two litters a year, and four of five young die in their first.
/// L: stomachs of alligators in Louisiana (Gabrey 2010): of big males 53% held crayfish
///    and crabs, 47% mammals, most of them nutria and muskrat, 44 to 67% fish and 8%
///    birds. The shares by weight here are a guess from that. Nutria and muskrat stand
///    under rabbits.
pub static SWAMP: Web = Web {
    name: "swamp",
    // Guess: as in the forest, for the dry half of the land.
    mice_kg: 6_000.0,
    members: &[
        Member {
            // Guess.
            yields: 0.35,
            ..of(Species::Deer, 400.0, 2.0)
        },
        Member {
            // Marsh rabbits, nutria and muskrat: guess.
            yields: 1.8,
            ..of(Species::Rabbit, 3000.0, 0.13)
        },
        Member {
            // Guess.
            yields: 0.9,
            ..of(Species::Squirrel, 5000.0, 0.03)
        },
        Member {
            // Many more than in the north: guess.
            eats: &[(Food::Plants, 0.45), (Food::Bits, 0.5), (Food::Mice, 0.05)],
            yields: 0.6,
            cleans: true,
            ..of(Species::Raccoon, 300.0, 0.4)
        },
        Member {
            // H. What it eats is a guess.
            eats: &[(Food::Plants, 0.87), (Food::Bits, 0.12), (Food::Mice, 0.01)],
            yields: 0.6,
            cleans: true,
            ..of(Species::Boar, 200.0, 2.5)
        },
        Member {
            // L. How many, and how much for a cold body of 115 kg: guess.
            eats: &[
                (Food::Fish, 0.46),
                (Food::Bits, 0.25),
                (Food::Of(Species::Rabbit), 0.13),
                (Food::Of(Species::Raccoon), 0.03),
                (Food::Of(Species::Boar), 0.08),
                (Food::Of(Species::Deer), 0.05),
            ],
            cleans: true,
            ..of(Species::Alligator, 100.0, 0.35)
        },
        Member {
            // O, at the upper end: no lynx here.
            eats: &[
                (Food::Of(Species::Rabbit), 0.6),
                (Food::Of(Species::Deer), 0.1),
                (Food::Of(Species::Squirrel), 0.15),
                (Food::Mice, 0.15),
            ],
            ..of(Species::Bobcat, 15.0, 0.7)
        },
        // The rest are guesses after the forest's.
        Member {
            eats: &[
                (Food::Of(Species::Rabbit), 0.45),
                (Food::Of(Species::Deer), 0.15),
                (Food::Mice, 0.17),
                (Food::Of(Species::Raccoon), 0.05),
                (Food::Plants, 0.12),
                (Food::Bits, 0.06),
            ],
            cleans: true,
            ..of(Species::Coyote, 5.0, 1.0)
        },
        Member {
            eats: &[
                (Food::Plants, 0.78),
                (Food::Bits, 0.15),
                (Food::Fish, 0.04),
                (Food::Of(Species::Deer), 0.03),
            ],
            cleans: true,
            ..of(Species::Bear, 5.0, 6.0)
        },
        Member {
            eats: &[
                (Food::Mice, 0.5),
                (Food::Of(Species::Squirrel), 0.25),
                (Food::Of(Species::Rabbit), 0.25),
            ],
            ..of(Species::Hawk, 12.0, 0.13)
        },
        Member {
            eats: &[(Food::Mice, 1.0)],
            ..of(Species::Owl, 12.0, 0.15)
        },
        Member {
            eats: &[(Food::Plants, 0.45), (Food::Bits, 0.5), (Food::Mice, 0.05)],
            cleans: true,
            ..of(Species::Crow, 80.0, 0.09)
        },
        Member {
            eats: &[
                (Food::Of(Species::Deer), 0.35),
                (Food::Of(Species::Raccoon), 0.15),
                (Food::Of(Species::Rabbit), 0.2),
                (Food::Bits, 0.3),
            ],
            cleans: true,
            ..of(Species::Vulture, 20.0, 0.14)
        },
    ],
};

/// The plains and open woods of the Serengeti and the Mara, 25,000 square kilometres
/// in all, where the herds follow the rain.
///
/// Sources, by letter:
/// P: Serengeti National Park, Wikipedia: 1.5 million wildebeest, of which some 250,000
///    die in a year; 250,000 zebras, of which 30,000 die; over 3000 lions, 5.41 leopards
///    on 100 km2, over 5000 elephants, some 3000 crocodiles at the crossings; 28,524
///    buffaloes and 3520 giraffes in the park's 14,763 km2.
/// S: Sinclair, Mduma and Brashares (Nature, 2003): in the north 22 lions, 50 hyenas, 12
///    leopards and 8 cheetahs on 100 km2. From 150 kg up hunters matter less and less:
///    23% of dead buffaloes and 5% of dead giraffes were killed, by lions alone, and no
///    grown elephant or hippopotamus.
/// T: tracked vultures of the Mara (PMC3885425): 1.3 million wildebeest, 180,000 zebras,
///    250,000 gazelles.
/// L: lions, San Diego Zoo's fact sheet: 5 to 8.5 kg a day at the least; 88% from their
///    own kills.
/// Z: Hayward on hyenas (2006): 3.8 to 4 kg of meat a day; a third of it found or taken,
///    on the Serengeti (Kruuk 1972).
///
/// Which part of its food each hunter gets from which kind is a guess after the numbers
/// of each kind and what S says of size.
pub static SAVANNA: Web = Web {
    name: "savanna",
    // Guess: half of the forest's.
    mice_kg: 5_000.0,
    members: &[
        Member {
            // P and T. A sixth of them die in a year, and as many are born.
            yields: 0.18,
            ..of(Species::Wildebeest, 5200.0, 4.5)
        },
        Member {
            // P and T
            yields: 0.12,
            ..of(Species::Zebra, 850.0, 6.0)
        },
        Member {
            // T. Yield: guess, with two fawns in a good year.
            yields: 0.45,
            ..of(Species::Gazelle, 1000.0, 0.7)
        },
        Member {
            // P. Yield: guess.
            yields: 0.1,
            ..of(Species::Buffalo, 190.0, 11.0)
        },
        Member {
            // P. Yield: guess.
            yields: 0.08,
            ..of(Species::Giraffe, 24.0, 16.0)
        },
        Member {
            // P. Yield: guess.
            yields: 0.04,
            ..of(Species::Elephant, 20.0, 50.0)
        },
        Member {
            // Guess, as none of these sources counts them.
            yields: 0.06,
            ..of(Species::Hippo, 20.0, 20.0)
        },
        Member {
            // P and L
            eats: &[
                (Food::Of(Species::Wildebeest), 0.545),
                (Food::Of(Species::Zebra), 0.23),
                (Food::Of(Species::Buffalo), 0.14),
                (Food::Of(Species::Giraffe), 0.015),
                (Food::Of(Species::Gazelle), 0.04),
                (Food::Of(Species::Hippo), 0.02),
                (Food::Of(Species::Elephant), 0.01),
            ],
            cleans: true,
            ..of(Species::Lion, 12.0, 6.5)
        },
        Member {
            // S, fewer over the whole country: guess. Z
            eats: &[
                (Food::Of(Species::Wildebeest), 0.748),
                (Food::Of(Species::Zebra), 0.13),
                (Food::Of(Species::Gazelle), 0.03),
                (Food::Of(Species::Buffalo), 0.05),
                (Food::Of(Species::Giraffe), 0.005),
                (Food::Of(Species::Elephant), 0.02),
                (Food::Of(Species::Hippo), 0.007),
                (Food::Bits, 0.01),
            ],
            cleans: true,
            ..of(Species::Hyena, 35.0, 3.9)
        },
        Member {
            // P. What it eats in a day: guess.
            eats: &[
                (Food::Of(Species::Gazelle), 0.35),
                (Food::Of(Species::Wildebeest), 0.45),
                (Food::Bits, 0.2),
            ],
            cleans: true,
            ..of(Species::Leopard, 5.4, 3.0)
        },
        Member {
            // S, fewer over the whole country: guess, as is what it eats in a day.
            eats: &[
                (Food::Of(Species::Gazelle), 0.7),
                (Food::Of(Species::Wildebeest), 0.3),
            ],
            ..of(Species::Cheetah, 2.0, 3.0)
        },
        Member {
            // P. How much for a cold body of 250 kg: guess after the alligator.
            eats: &[
                (Food::Fish, 0.4),
                (Food::Of(Species::Wildebeest), 0.4),
                (Food::Of(Species::Zebra), 0.08),
                (Food::Of(Species::Gazelle), 0.04),
                (Food::Of(Species::Hippo), 0.03),
                (Food::Bits, 0.05),
            ],
            cleans: true,
            ..of(Species::Crocodile, 12.0, 0.7)
        },
        Member {
            // Guess, both how many and how much.
            eats: &[
                (Food::Of(Species::Wildebeest), 0.745),
                (Food::Of(Species::Zebra), 0.1),
                (Food::Of(Species::Buffalo), 0.05),
                (Food::Of(Species::Elephant), 0.03),
                (Food::Of(Species::Hippo), 0.01),
                (Food::Of(Species::Giraffe), 0.005),
                (Food::Of(Species::Gazelle), 0.02),
                (Food::Bits, 0.04),
            ],
            cleans: true,
            ..of(Species::Griffon, 60.0, 0.5)
        },
    ],
};

/// Monterey Bay, from the rocks to the canyon.
///
/// Sources, by letter:
/// K: what killer whales killed in the bay, 2006 to 2021 (McInnes 2024): 48% California sea
///    lions, 22% grey whale calves, 7% elephant seals, 6% harbour seals, 11% dolphins and
///    porpoises, by number.
/// S: 266 grown and nearly grown white sharks between Monterey Bay and Bodega Bay
///    (Kanive 2021).
///
/// The bay is open. Its hunters pass through and eat elsewhere for the rest of the time, so
/// [`Web::ledger`] does not come out even here.
///
/// How many of the others live there and what they eat in a day are guesses. The shares of the
/// orcas are by number and not by weight.
pub static MONTEREY: Web = Web {
    name: "Monterey Bay",
    mice_kg: 1.0,
    members: &[
        Member {
            eats: &[(Food::Fish, 1.0)],
            ..of(Species::SeaLion, 400.0, 8.0)
        },
        Member {
            eats: &[(Food::Fish, 1.0)],
            ..of(Species::HarborSeal, 150.0, 4.0)
        },
        Member {
            eats: &[(Food::Fish, 1.0)],
            ..of(Species::ElephantSeal, 100.0, 20.0)
        },
        Member {
            eats: &[(Food::Bits, 1.0)],
            ..of(Species::SeaOtter, 150.0, 6.0)
        },
        Member {
            eats: &[(Food::Bits, 1.0)],
            ..of(Species::GreyWhale, 25.0, 50.0)
        },
        Member {
            eats: &[(Food::Fish, 1.0)],
            ..of(Species::Dolphin, 200.0, 6.0)
        },
        Member {
            // S, over some thousand square kilometres of coast.
            eats: &[
                (Food::Fish, 0.4),
                (Food::Of(Species::SeaLion), 0.2),
                (Food::Of(Species::HarborSeal), 0.1),
                (Food::Of(Species::ElephantSeal), 0.3),
            ],
            ..of(Species::WhiteShark, 4.0, 10.0)
        },
        Member {
            // K. How many: guess, for a few of the 180 that pass through.
            eats: &[
                (Food::Of(Species::SeaLion), 0.48),
                (Food::Of(Species::GreyWhale), 0.24),
                (Food::Of(Species::ElephantSeal), 0.08),
                (Food::Of(Species::HarborSeal), 0.07),
                (Food::Of(Species::Dolphin), 0.13),
            ],
            ..of(Species::Orca, 4.0, 100.0)
        },
        Member {
            eats: &[(Food::Bits, 0.6), (Food::Fish, 0.4)],
            ..of(Species::Humpback, 5.0, 1200.0)
        },
    ],
};
