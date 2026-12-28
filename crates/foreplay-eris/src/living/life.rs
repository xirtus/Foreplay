//! What a being is: a body with needs, and for people a mind with money,
//! work, friends, grudges and a past.

use crate::brain::Brain;
use crate::inner::{Habits, Hearsay, Memories, Strain};
use crate::living::circles::{Secret, Values};
use crate::living::land::{Leg, PlaceId, PlaceKind};
use crate::living::love::Heart;
use crate::living::story::EventId;
use crate::living::stuff::Smear;
use crate::living::trust::Vow;
use crate::living::ways::{Craving, Injury};
use bevy_math::Vec2;
use foreplay_ai::living_routines::Chronotype;
use serde::{Deserialize, Serialize};

pub type Id = u32;
/// Seconds since the world began, on Monday at midnight.
pub type Time = u32;

pub const MINUTE: Time = 60;
pub const HOUR: Time = 3600;
pub const DAY: Time = 24 * HOUR;

/// Hour of the day, `0.0..24.0`.
pub fn hour(now: Time) -> f32 {
    (now % DAY) as f32 / HOUR as f32
}

/// How dark it is, from 0 (day) to 1 (night).
pub fn dark(now: Time) -> f32 {
    let h = hour(now);
    let from_noon = (h - 12.5).abs();
    ((from_noon - 6.2) / 1.6).clamp(0.0, 1.0)
}

/// Rises from 0 at `low` to 1 at `high`, slow at both ends.
pub fn rise(x: f32, low: f32, high: f32) -> f32 {
    let t = ((x - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Species {
    Deer,
    Rabbit,
    Raccoon,
    Coyote,
    Puma,
    Hawk,
    Owl,
    Crow,
    Bear,
    /// Lives with people, as the dog does. See [`crate::living::stuff`].
    Cat,
    Dog,
    /// No town starts with these. A game puts them where they belong, by hand or
    /// with a [`Web`](crate::living::web::Web). New kinds go at the end: a folded
    /// world counts by place in this list.
    Wolf,
    Lynx,
    Fox,
    Squirrel,
    Elk,
    Eagle,
    Vulture,
    Bobcat,
    Bison,
    /// Wild boar, and the hogs gone wild that live like them.
    Boar,
    Alligator,
    // Of the African savanna.
    Lion,
    /// The spotted one.
    Hyena,
    Leopard,
    Cheetah,
    Zebra,
    Wildebeest,
    /// Thomson's.
    Gazelle,
    /// The Cape buffalo.
    Buffalo,
    Giraffe,
    Elephant,
    Hippo,
    /// Of the Nile.
    Crocodile,
    /// The vultures of Africa's plains, white-backed and Rüppell's.
    Griffon,
    // Of Monterey Bay.
    /// The Californian one.
    SeaLion,
    HarborSeal,
    ElephantSeal,
    SeaOtter,
    /// A calf with its mother, on the way north.
    GreyWhale,
    Dolphin,
    WhiteShark,
    /// The ones that pass through and hunt mammals.
    Orca,
    Humpback,
}

/// How one kind of animal lives.
#[derive(Clone, Debug)]
pub struct Nature {
    pub name: &'static str,
    pub hours: Chronotype,
    /// Kilograms of a grown animal.
    pub mass: f32,
    /// Metres per second, going somewhere without haste.
    pub speed: f32,
    /// Hours from a full belly to starving, and from a full drink to dying of thirst.
    pub hunger_hours: f32,
    pub thirst_hours: f32,
    pub grazes: bool,
    pub scavenges: bool,
    /// Finds small food by itself (eggs, insects, berries), as a share of its needs.
    pub forages: f32,
    /// Mice it catches in one outing where there are many, as a share of a full belly.
    pub mouses: f32,
    /// Fish it catches in one outing on a good day.
    pub fishes: f32,
    /// What it hunts, and how often a good try works.
    pub prey: &'static [(Species, f32)],
    pub herd: usize,
    /// Days between litters, and how many young live to run.
    pub litter_days: f32,
    pub litter: usize,
    pub den: PlaceKind,
    /// How many a town's country starts with.
    pub start: usize,
    /// Lives in the sea. See [`crate::living::sea`].
    pub sea: bool,
}

impl Nature {
    /// Nothing in particular, to write a new kind down on top of: only what sets it
    /// apart needs a line, and a new field here changes nobody.
    pub const PLAIN: Self = Self {
        name: "",
        hours: Chronotype::Crepuscular,
        mass: 1.0,
        speed: 1.5,
        hunger_hours: 90.0,
        thirst_hours: 80.0,
        grazes: false,
        scavenges: false,
        forages: 0.0,
        mouses: 0.0,
        fishes: 0.0,
        prey: &[],
        herd: 1,
        litter_days: 365.0,
        litter: 1,
        den: PlaceKind::Woods,
        start: 0,
        sea: false,
    };

    /// Lives in the sea and finds its water in its food.
    const SEA: Self = Self {
        sea: true,
        thirst_hours: 1e9,
        den: PlaceKind::Deep,
        ..Self::PLAIN
    };
}

impl Species {
    pub const ALL: [Self; 44] = [
        Self::Deer,
        Self::Rabbit,
        Self::Raccoon,
        Self::Coyote,
        Self::Puma,
        Self::Hawk,
        Self::Owl,
        Self::Crow,
        Self::Bear,
        Self::Cat,
        Self::Dog,
        Self::Wolf,
        Self::Lynx,
        Self::Fox,
        Self::Squirrel,
        Self::Elk,
        Self::Eagle,
        Self::Vulture,
        Self::Bobcat,
        Self::Bison,
        Self::Boar,
        Self::Alligator,
        Self::Lion,
        Self::Hyena,
        Self::Leopard,
        Self::Cheetah,
        Self::Zebra,
        Self::Wildebeest,
        Self::Gazelle,
        Self::Buffalo,
        Self::Giraffe,
        Self::Elephant,
        Self::Hippo,
        Self::Crocodile,
        Self::Griffon,
        Self::SeaLion,
        Self::HarborSeal,
        Self::ElephantSeal,
        Self::SeaOtter,
        Self::GreyWhale,
        Self::Dolphin,
        Self::WhiteShark,
        Self::Orca,
        Self::Humpback,
    ];

    /// It is above the roads and the mud.
    pub fn flies(self) -> bool {
        matches!(
            self,
            Self::Hawk | Self::Owl | Self::Crow | Self::Eagle | Self::Vulture | Self::Griffon
        )
    }

    pub fn nature(self) -> &'static Nature {
        use Chronotype::{Crepuscular, Diurnal, Nocturnal};
        static ALL: [Nature; 44] = [
            Nature {
                name: "deer",
                hours: Crepuscular,
                mass: 70.0,
                speed: 1.5,
                hunger_hours: 90.0,
                thirst_hours: 70.0,
                grazes: true,
                scavenges: false,
                forages: 0.0,
                mouses: 0.0,
                fishes: 0.0,
                prey: &[],
                herd: 4,
                litter_days: 140.0,
                litter: 1,
                den: PlaceKind::Woods,
                start: 22,
                sea: false,
            },
            Nature {
                name: "rabbit",
                hours: Crepuscular,
                mass: 1.8,
                speed: 1.2,
                hunger_hours: 50.0,
                thirst_hours: 90.0,
                grazes: true,
                scavenges: false,
                forages: 0.0,
                mouses: 0.0,
                fishes: 0.0,
                prey: &[],
                herd: 3,
                litter_days: 32.0,
                litter: 4,
                den: PlaceKind::Meadow,
                start: 46,
                sea: false,
            },
            Nature {
                name: "raccoon",
                hours: Nocturnal,
                mass: 7.0,
                speed: 1.0,
                hunger_hours: 80.0,
                thirst_hours: 60.0,
                grazes: false,
                scavenges: true,
                forages: 0.6,
                mouses: 0.05,
                fishes: 0.0,
                prey: &[],
                herd: 1,
                litter_days: 110.0,
                litter: 3,
                den: PlaceKind::Woods,
                start: 9,
                sea: false,
            },
            Nature {
                name: "coyote",
                hours: Nocturnal,
                mass: 14.0,
                speed: 2.2,
                hunger_hours: 130.0,
                thirst_hours: 70.0,
                grazes: false,
                scavenges: true,
                forages: 0.3,
                mouses: 0.3,
                fishes: 0.0,
                prey: &[
                    (Species::Rabbit, 0.34),
                    (Species::Raccoon, 0.07),
                    (Species::Deer, 0.03),
                    (Species::Cat, 0.12),
                    (Species::Squirrel, 0.08),
                    (Species::Fox, 0.04),
                    (Species::Elk, 0.01),
                ],
                herd: 2,
                litter_days: 300.0,
                litter: 3,
                den: PlaceKind::Ridge,
                start: 5,
                sea: false,
            },
            Nature {
                name: "puma",
                hours: Nocturnal,
                mass: 60.0,
                speed: 1.6,
                hunger_hours: 330.0,
                thirst_hours: 80.0,
                grazes: false,
                scavenges: false,
                forages: 0.0,
                mouses: 0.0,
                fishes: 0.0,
                prey: &[
                    (Species::Deer, 0.24),
                    (Species::Raccoon, 0.2),
                    (Species::Coyote, 0.06),
                    (Species::Elk, 0.12),
                    (Species::Bobcat, 0.04),
                ],
                herd: 1,
                litter_days: 500.0,
                litter: 2,
                den: PlaceKind::Ridge,
                start: 1,
                sea: false,
            },
            Nature {
                name: "hawk",
                hours: Diurnal,
                mass: 1.1,
                speed: 11.0,
                hunger_hours: 90.0,
                thirst_hours: 110.0,
                grazes: false,
                scavenges: false,
                forages: 0.0,
                mouses: 0.55,
                fishes: 0.0,
                prey: &[(Species::Rabbit, 0.12), (Species::Squirrel, 0.14)],
                herd: 1,
                litter_days: 360.0,
                litter: 1,
                den: PlaceKind::Woods,
                start: 2,
                sea: false,
            },
            Nature {
                name: "owl",
                hours: Nocturnal,
                mass: 1.4,
                speed: 9.0,
                hunger_hours: 90.0,
                thirst_hours: 120.0,
                grazes: false,
                scavenges: false,
                forages: 0.0,
                mouses: 0.6,
                fishes: 0.0,
                prey: &[],
                herd: 1,
                litter_days: 360.0,
                litter: 1,
                den: PlaceKind::Woods,
                start: 2,
                sea: false,
            },
            Nature {
                name: "crow",
                hours: Diurnal,
                mass: 0.5,
                speed: 10.0,
                hunger_hours: 60.0,
                thirst_hours: 50.0,
                grazes: false,
                scavenges: true,
                forages: 0.8,
                mouses: 0.05,
                fishes: 0.0,
                prey: &[],
                herd: 3,
                litter_days: 360.0,
                litter: 2,
                den: PlaceKind::Woods,
                start: 7,
                sea: false,
            },
            Nature {
                name: "bear",
                hours: Crepuscular,
                mass: 130.0,
                speed: 1.5,
                hunger_hours: 170.0,
                thirst_hours: 80.0,
                grazes: false,
                scavenges: true,
                forages: 0.5,
                mouses: 0.0,
                fishes: 9.0,
                prey: &[(Species::Deer, 0.05), (Species::Elk, 0.02)],
                herd: 1,
                litter_days: 420.0,
                litter: 2,
                den: PlaceKind::Woods,
                start: 2,
                sea: false,
            },
            Nature {
                name: "cat",
                hours: Crepuscular,
                mass: 4.0,
                speed: 1.1,
                hunger_hours: 60.0,
                thirst_hours: 70.0,
                grazes: false,
                scavenges: false,
                forages: 0.0,
                mouses: 0.3,
                fishes: 0.0,
                prey: &[],
                herd: 1,
                litter_days: 400.0,
                litter: 0,
                den: PlaceKind::Home,
                start: 0,
                sea: false,
            },
            Nature {
                name: "dog",
                hours: Diurnal,
                mass: 18.0,
                speed: 1.5,
                hunger_hours: 90.0,
                thirst_hours: 60.0,
                grazes: false,
                scavenges: false,
                forages: 0.0,
                mouses: 0.0,
                fishes: 0.0,
                prey: &[],
                herd: 1,
                litter_days: 400.0,
                litter: 0,
                den: PlaceKind::Home,
                start: 0,
                sea: false,
            },
            Nature {
                name: "wolf",
                hours: Crepuscular,
                mass: 38.0,
                speed: 2.1,
                hunger_hours: 260.0,
                thirst_hours: 80.0,
                grazes: false,
                scavenges: true,
                forages: 0.1,
                mouses: 0.1,
                fishes: 0.0,
                prey: &[
                    (Species::Deer, 0.14),
                    (Species::Rabbit, 0.2),
                    (Species::Raccoon, 0.1),
                    (Species::Elk, 0.12),
                    (Species::Coyote, 0.05),
                    (Species::Bison, 0.015),
                ],
                herd: 4,
                litter_days: 365.0,
                litter: 4,
                den: PlaceKind::Ridge,
                start: 0,
                sea: false,
            },
            Nature {
                name: "lynx",
                hours: Crepuscular,
                mass: 20.0,
                speed: 1.3,
                hunger_hours: 200.0,
                thirst_hours: 90.0,
                grazes: false,
                scavenges: false,
                forages: 0.0,
                mouses: 0.35,
                fishes: 0.0,
                prey: &[
                    (Species::Rabbit, 0.35),
                    (Species::Deer, 0.03),
                    (Species::Squirrel, 0.14),
                ],
                herd: 1,
                litter_days: 365.0,
                litter: 2,
                den: PlaceKind::Woods,
                start: 0,
                sea: false,
            },
            Nature {
                name: "fox",
                hours: Nocturnal,
                mass: 4.8,
                speed: 1.9,
                hunger_hours: 110.0,
                thirst_hours: 80.0,
                scavenges: true,
                forages: 0.35,
                mouses: 0.5,
                prey: &[(Species::Rabbit, 0.22), (Species::Squirrel, 0.07)],
                herd: 2,
                litter_days: 300.0,
                litter: 3,
                ..Nature::PLAIN
            },
            // Lives on cones, buds and mushrooms.
            Nature {
                name: "squirrel",
                hours: Diurnal,
                mass: 0.23,
                speed: 1.4,
                hunger_hours: 50.0,
                thirst_hours: 110.0,
                forages: 0.95,
                litter_days: 48.0,
                litter: 3,
                ..Nature::PLAIN
            },
            Nature {
                name: "elk",
                mass: 270.0,
                speed: 1.6,
                hunger_hours: 90.0,
                thirst_hours: 70.0,
                grazes: true,
                herd: 5,
                litter_days: 180.0,
                ..Nature::PLAIN
            },
            Nature {
                name: "golden eagle",
                hours: Diurnal,
                mass: 4.6,
                speed: 13.0,
                hunger_hours: 150.0,
                thirst_hours: 130.0,
                scavenges: true,
                mouses: 0.1,
                prey: &[
                    (Species::Rabbit, 0.26),
                    (Species::Squirrel, 0.12),
                    (Species::Fox, 0.03),
                    (Species::Deer, 0.006),
                ],
                herd: 2,
                den: PlaceKind::Ridge,
                ..Nature::PLAIN
            },
            // Finds the dead by their smell and leaves the living alone.
            Nature {
                name: "turkey vulture",
                hours: Diurnal,
                mass: 1.8,
                speed: 11.0,
                hunger_hours: 260.0,
                thirst_hours: 160.0,
                scavenges: true,
                forages: 0.3,
                herd: 3,
                litter: 2,
                den: PlaceKind::Ridge,
                ..Nature::PLAIN
            },
            Nature {
                name: "bobcat",
                mass: 9.0,
                speed: 1.4,
                hunger_hours: 150.0,
                thirst_hours: 90.0,
                mouses: 0.3,
                prey: &[
                    (Species::Rabbit, 0.3),
                    (Species::Squirrel, 0.14),
                    (Species::Deer, 0.02),
                ],
                litter: 2,
                ..Nature::PLAIN
            },
            // Too strong for wolves but when old, young or deep in snow.
            Nature {
                name: "bison",
                hours: Diurnal,
                mass: 550.0,
                speed: 1.4,
                hunger_hours: 110.0,
                thirst_hours: 70.0,
                grazes: true,
                herd: 7,
                den: PlaceKind::Meadow,
                ..Nature::PLAIN
            },
            // Roots, acorns, grubs, and whatever lies dead.
            Nature {
                name: "wild boar",
                mass: 80.0,
                speed: 1.5,
                hunger_hours: 120.0,
                thirst_hours: 60.0,
                grazes: true,
                scavenges: true,
                forages: 0.5,
                mouses: 0.02,
                herd: 5,
                litter_days: 240.0,
                litter: 2,
                ..Nature::PLAIN
            },
            // Lies at the water and waits. Cold blood lives long on one meal.
            Nature {
                name: "alligator",
                hours: Nocturnal,
                mass: 115.0,
                speed: 0.6,
                hunger_hours: 1400.0,
                thirst_hours: 400.0,
                scavenges: true,
                forages: 0.35,
                fishes: 0.7,
                prey: &[
                    (Species::Raccoon, 0.16),
                    (Species::Rabbit, 0.10),
                    (Species::Boar, 0.06),
                    (Species::Deer, 0.05),
                ],
                litter: 2,
                den: PlaceKind::Waterhole,
                ..Nature::PLAIN
            },
            // One hunt in four or five works for it on the Serengeti (Schaller 1972: 23%).
            // The big ones take the pride.
            Nature {
                name: "lion",
                hours: Nocturnal,
                mass: 150.0,
                speed: 1.4,
                hunger_hours: 330.0,
                thirst_hours: 110.0,
                scavenges: true,
                prey: &[
                    (Species::Wildebeest, 0.23),
                    (Species::Zebra, 0.2),
                    (Species::Gazelle, 0.10),
                    (Species::Buffalo, 0.08),
                    (Species::Giraffe, 0.03),
                    (Species::Hyena, 0.02),
                ],
                herd: 4,
                litter_days: 500.0,
                litter: 2,
                den: PlaceKind::Ridge,
                ..Nature::PLAIN
            },
            // Hunts most of what it eats and runs its prey down; the rest it finds or takes.
            Nature {
                name: "spotted hyena",
                hours: Nocturnal,
                mass: 60.0,
                speed: 2.4,
                hunger_hours: 240.0,
                thirst_hours: 90.0,
                scavenges: true,
                prey: &[
                    (Species::Wildebeest, 0.17),
                    (Species::Zebra, 0.12),
                    (Species::Gazelle, 0.12),
                ],
                herd: 4,
                litter_days: 480.0,
                litter: 2,
                den: PlaceKind::Ridge,
                ..Nature::PLAIN
            },
            Nature {
                name: "leopard",
                hours: Nocturnal,
                mass: 50.0,
                speed: 1.4,
                hunger_hours: 280.0,
                thirst_hours: 120.0,
                scavenges: true,
                prey: &[(Species::Gazelle, 0.24), (Species::Wildebeest, 0.06)],
                litter_days: 480.0,
                litter: 2,
                ..Nature::PLAIN
            },
            // By day, when lions and hyenas sleep.
            Nature {
                name: "cheetah",
                hours: Diurnal,
                mass: 45.0,
                speed: 1.6,
                hunger_hours: 220.0,
                thirst_hours: 130.0,
                prey: &[(Species::Gazelle, 0.38), (Species::Wildebeest, 0.04)],
                litter_days: 540.0,
                litter: 3,
                den: PlaceKind::Meadow,
                ..Nature::PLAIN
            },
            Nature {
                name: "zebra",
                hours: Diurnal,
                mass: 230.0,
                speed: 1.5,
                hunger_hours: 100.0,
                thirst_hours: 70.0,
                grazes: true,
                herd: 6,
                litter_days: 400.0,
                den: PlaceKind::Meadow,
                ..Nature::PLAIN
            },
            Nature {
                name: "wildebeest",
                hours: Diurnal,
                mass: 180.0,
                speed: 1.5,
                hunger_hours: 100.0,
                thirst_hours: 70.0,
                grazes: true,
                herd: 12,
                litter_days: 330.0,
                den: PlaceKind::Meadow,
                ..Nature::PLAIN
            },
            Nature {
                name: "gazelle",
                hours: Diurnal,
                mass: 20.0,
                speed: 1.4,
                hunger_hours: 80.0,
                thirst_hours: 130.0,
                grazes: true,
                herd: 8,
                litter_days: 182.0,
                den: PlaceKind::Meadow,
                ..Nature::PLAIN
            },
            Nature {
                name: "buffalo",
                mass: 550.0,
                speed: 1.3,
                hunger_hours: 120.0,
                thirst_hours: 60.0,
                grazes: true,
                herd: 8,
                litter_days: 500.0,
                den: PlaceKind::Meadow,
                ..Nature::PLAIN
            },
            Nature {
                name: "giraffe",
                hours: Diurnal,
                mass: 900.0,
                speed: 1.4,
                hunger_hours: 120.0,
                thirst_hours: 150.0,
                grazes: true,
                herd: 3,
                litter_days: 600.0,
                ..Nature::PLAIN
            },
            // Nothing here dares to touch a grown one.
            Nature {
                name: "elephant",
                hours: Diurnal,
                mass: 3500.0,
                speed: 1.4,
                hunger_hours: 140.0,
                thirst_hours: 70.0,
                grazes: true,
                herd: 4,
                litter_days: 1500.0,
                ..Nature::PLAIN
            },
            // In the water by day, out on the grass by night.
            Nature {
                name: "hippo",
                hours: Nocturnal,
                mass: 1400.0,
                speed: 1.0,
                hunger_hours: 180.0,
                thirst_hours: 60.0,
                grazes: true,
                herd: 5,
                litter_days: 700.0,
                den: PlaceKind::Waterhole,
                ..Nature::PLAIN
            },
            // As the alligator: it waits where the herds come to drink.
            Nature {
                name: "crocodile",
                hours: Nocturnal,
                mass: 250.0,
                speed: 0.6,
                hunger_hours: 1800.0,
                thirst_hours: 400.0,
                scavenges: true,
                forages: 0.1,
                fishes: 1.5,
                prey: &[
                    (Species::Wildebeest, 0.1),
                    (Species::Zebra, 0.07),
                    (Species::Gazelle, 0.1),
                ],
                litter: 2,
                den: PlaceKind::Waterhole,
                ..Nature::PLAIN
            },
            // Kills nothing. It finds the dead from the air, before anybody else.
            Nature {
                name: "griffon vulture",
                hours: Diurnal,
                mass: 6.0,
                speed: 12.0,
                hunger_hours: 280.0,
                thirst_hours: 160.0,
                scavenges: true,
                forages: 0.05,
                herd: 4,
                ..Nature::PLAIN
            },
            // The sea. Weights are the usual ones; how long they last without food is a guess,
            // set so that the bay can feed them.
            Nature {
                name: "sea lion",
                hours: Diurnal,
                mass: 150.0,
                speed: 2.5,
                hunger_hours: 150.0,
                forages: 1.0,
                herd: 5,
                den: PlaceKind::Rocks,
                ..Nature::SEA
            },
            Nature {
                name: "harbor seal",
                hours: Diurnal,
                mass: 85.0,
                speed: 1.6,
                hunger_hours: 130.0,
                forages: 1.0,
                herd: 4,
                den: PlaceKind::Rocks,
                ..Nature::SEA
            },
            Nature {
                name: "elephant seal",
                mass: 600.0,
                speed: 1.5,
                hunger_hours: 500.0,
                forages: 1.0,
                herd: 5,
                den: PlaceKind::Rocks,
                ..Nature::SEA
            },
            // Eats a quarter of its weight in a day, wrapped in kelp when it sleeps.
            Nature {
                name: "sea otter",
                hours: Diurnal,
                mass: 25.0,
                speed: 0.8,
                hunger_hours: 45.0,
                forages: 1.0,
                herd: 3,
                den: PlaceKind::Kelp,
                ..Nature::SEA
            },
            // It drinks milk on the way. Its mother has not eaten since Mexico.
            Nature {
                name: "grey whale calf",
                hours: Diurnal,
                mass: 2000.0,
                speed: 1.2,
                hunger_hours: 90.0,
                forages: 1.0,
                herd: 2,
                ..Nature::SEA
            },
            Nature {
                name: "dolphin",
                hours: Diurnal,
                mass: 100.0,
                speed: 3.0,
                hunger_hours: 90.0,
                forages: 1.0,
                herd: 8,
                ..Nature::SEA
            },
            // It finds fish as well. It bites otters and lets go of them.
            Nature {
                name: "white shark",
                mass: 900.0,
                speed: 1.3,
                hunger_hours: 700.0,
                forages: 0.35,
                prey: &[
                    (Species::SeaLion, 0.4),
                    (Species::HarborSeal, 0.48),
                    (Species::ElephantSeal, 0.48),
                    (Species::SeaOtter, 0.3),
                ],
                ..Nature::SEA
            },
            // McInnes 2024: every sea lion they were seen to attack died, and 19 of 20 calves.
            // The others are guesses.
            Nature {
                name: "orca",
                hours: Diurnal,
                mass: 4000.0,
                speed: 2.5,
                hunger_hours: 1100.0,
                forages: 0.02,
                prey: &[
                    (Species::SeaLion, 0.9),
                    (Species::GreyWhale, 0.9),
                    (Species::ElephantSeal, 0.8),
                    (Species::HarborSeal, 0.8),
                    (Species::Dolphin, 0.06),
                ],
                herd: 4,
                litter_days: 1500.0,
                ..Nature::SEA
            },
            Nature {
                name: "humpback whale",
                hours: Diurnal,
                mass: 30_000.0,
                speed: 1.5,
                hunger_hours: 200.0,
                forages: 1.0,
                litter_days: 700.0,
                ..Nature::SEA
            },
        ];
        &ALL[self as usize]
    }
}

/// What a being is busy with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    Idle,
    Sleep,
    Eat,
    EatOut,
    Shop,
    Work,
    SeekWork,
    /// Asks this friend for money.
    Ask(Id),
    Soup,
    Bar,
    Visit(Id),
    Wash,
    Toilet,
    /// Plays for money at the bar.
    Cards,
    /// At a meeting of this circle.
    Circle(u32),
    /// Before the gate of the place they work at.
    Picket,
    /// At the home of this person, with others.
    Party(Id),
    /// Keeps the player company.
    Along(Id),
    /// With somebody, as promised.
    Meet(Id),
    /// Out with the one they love.
    Date(Id),
    /// At the funeral of this person.
    Mourn(Id),
    /// In class.
    Study,
    /// Making something of their own in a studio.
    Make,
    Park,
    Fish,
    Steal,
    Mug,
    Burgle,
    SellCar,
    BuyCar,
    FindHome,
    Heal,
    Jail,
    /// An officer out on a case.
    Answer(u32),
    Patrol,
    // Animals.
    Drink,
    Graze,
    Forage,
    Hunt,
    /// Hunts mice.
    Mouse,
    /// Catches fish with its paws.
    Catch,
    /// Eats from this carcass.
    Carcass(u32),
    Bins,
    Hens,
    /// Goes where something smells of food.
    Nose,
    /// A cat or dog, at home.
    Bowl,
    Roam,
    Rest,
}

/// One step of the thinking that led to what a being is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Hungry,
    Thirsty,
    Tired,
    Lonely,
    Bored,
    Hurt,
    NoFood,
    NoMoney,
    LowMoney,
    NoJob,
    NoHome,
    ShiftStarts,
    TriedEverywhere,
    AFriendMightHelp,
    NothingToLose,
    OnDuty,
    Safe,
    Afraid,
    SmellsPrey,
    FoundCarcass,
    ManyMice,
    SalmonRun,
    Winter,
    TownIsQuiet,
    HeardOfWork,
    InLove,
    Grieves,
    Idea,
    Promised,
    Dirty,
    MustGo,
    Craves,
    Invited,
    Belongs,
    Strikes,
    SmellsFood,
    GoesRound,
    NotAlone,
    Escorts,
    Season,
}

impl Why {
    pub const ALL: [Self; 40] = [
        Self::Hungry,
        Self::Thirsty,
        Self::Tired,
        Self::Lonely,
        Self::Bored,
        Self::Hurt,
        Self::NoFood,
        Self::NoMoney,
        Self::LowMoney,
        Self::NoJob,
        Self::NoHome,
        Self::ShiftStarts,
        Self::TriedEverywhere,
        Self::AFriendMightHelp,
        Self::NothingToLose,
        Self::OnDuty,
        Self::Safe,
        Self::Afraid,
        Self::SmellsPrey,
        Self::FoundCarcass,
        Self::ManyMice,
        Self::SalmonRun,
        Self::Winter,
        Self::TownIsQuiet,
        Self::HeardOfWork,
        Self::InLove,
        Self::Grieves,
        Self::Idea,
        Self::Promised,
        Self::Dirty,
        Self::MustGo,
        Self::Craves,
        Self::Invited,
        Self::Belongs,
        Self::Strikes,
        Self::SmellsFood,
        Self::GoesRound,
        Self::NotAlone,
        Self::Escorts,
        Self::Season,
    ];

    pub fn words(self) -> &'static str {
        match self {
            Self::Hungry => "hungry",
            Self::Thirsty => "thirsty",
            Self::Tired => "tired",
            Self::Lonely => "wants company",
            Self::Bored => "wants a change",
            Self::Hurt => "hurt",
            Self::NoFood => "nothing to eat at home",
            Self::NoMoney => "no money for food",
            Self::LowMoney => "money is running out",
            Self::NoJob => "no job",
            Self::NoHome => "no home",
            Self::ShiftStarts => "the shift starts soon",
            Self::TriedEverywhere => "asked everywhere for work already",
            Self::AFriendMightHelp => "a friend might help",
            Self::NothingToLose => "sees no honest way left",
            Self::OnDuty => "on duty",
            Self::Safe => "feels safe here",
            Self::Afraid => "remembers danger at the other places",
            Self::SmellsPrey => "knows prey comes here",
            Self::FoundCarcass => "smells a carcass",
            Self::ManyMice => "hears mice in the grass",
            Self::SalmonRun => "the salmon are running",
            Self::Winter => "sleeps through the winter",
            Self::TownIsQuiet => "the town is asleep",
            Self::HeardOfWork => "heard they need people",
            Self::InLove => "in love",
            Self::Dirty => "needs a wash",
            Self::MustGo => "cannot wait",
            Self::Craves => "cannot leave it alone",
            Self::Invited => "invited",
            Self::Belongs => "one of them",
            Self::Strikes => "on strike",
            Self::SmellsFood => "smells food",
            Self::GoesRound => "keeps clear of a bad street",
            Self::NotAlone => "has a friend along",
            Self::Escorts => "sees a friend home",
            Self::Season => "the time of year for it",
            Self::Promised => "gave their word",
            Self::Grieves => "says goodbye",
            Self::Idea => "cannot let go of an idea",
        }
    }
}

/// Something decided on, to be done at the end of a journey.
#[derive(Clone, Debug)]
pub struct Plan {
    pub act: Act,
    pub place: PlaceId,
    pub lasts: Time,
    pub why: Vec<Why>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Walk,
    Drive,
    /// Straight over the country, or through the air.
    Wild,
}

#[derive(Clone, Debug)]
pub struct Trip {
    pub plan: Plan,
    pub mode: Mode,
    pub legs: Vec<Leg>,
    pub from: Vec2,
    pub to: Vec2,
    pub left: Time,
    pub arrive: Time,
    /// The street near the player moves this one: see [`crate::living::street`].
    pub held: bool,
    /// Set off late.
    pub late: bool,
    /// It ends in a crash that the driver wants.
    pub staged: bool,
    /// Will crash on the way unless somebody is watching.
    pub crash: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Soul {
    /// Index into [`crate::living::World::folk`].
    Person(u32),
    Animal(Species),
}

/// The last thing that happened to a being in each part of its life. New
/// events name one of these as their cause, and that is what ties a story.
#[derive(Clone, Copy, Debug, Default)]
pub struct Threads {
    pub money: EventId,
    pub work: EventId,
    pub body: EventId,
    pub law: EventId,
    pub home: EventId,
    pub love: EventId,
    /// What they rent a studio for.
    pub dream: EventId,
}

#[derive(Clone, Debug)]
pub struct Being {
    pub name: String,
    pub soul: Soul,
    pub town: u16,
    pub alive: bool,
    pub born: Time,
    /// Where it is, or where it last was when on a trip.
    pub at: PlaceId,
    pub trip: Option<Trip>,
    pub act: Act,
    pub since: Time,
    pub until: Time,
    pub why: Vec<Why>,
    /// Needs, from 0 (none) to 1 (desperate), as they were at `felt`.
    pub felt: Time,
    pub hunger: f32,
    pub thirst: f32,
    pub tired: f32,
    /// 1 is well, 0 is dead.
    pub health: f32,
    pub threads: Threads,
    /// Only the newest alarm for a being counts.
    pub(crate) stamp: u32,
    /// Places that were dangerous, and how frightening they still are.
    pub fear: Vec<(PlaceId, f32)>,
    /// How bad every three hours of the day turned out to be there, 255 the worst: for animals
    /// at a water, for people wherever something happened to them or to others. This fades by going there and finding nothing wrong, not with time.
    pub bad_hours: Vec<(PlaceId, [u8; 8])>,
    pub bred: Time,
    /// Animals: others it has met, friends above 0 and those it gives way to below.
    pub known: Vec<(Id, f32)>,
    /// Cats and dogs: whose they are.
    pub owner: Option<Id>,
    /// What sticks to shoes, paws or fur.
    pub on: Vec<Smear>,
    /// The poison in the body, where 1 is deadly.
    pub dose: Option<Smear>,
    /// Decides what comes next: see [`crate::living::minds`].
    pub brain: Brain,
    /// How much pressed on it when it last set off.
    pub(crate) pressed: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Trade {
    Cook,
    Clerk,
    Mechanic,
    Hand,
    Mill,
    Barkeep,
    Nurse,
    Officer,
    /// In an office.
    Desk,
    /// In a lab.
    Researcher,
}

impl Trade {
    pub const COUNT: usize = 10;
    pub const ALL: [Self; Self::COUNT] = [
        Self::Cook,
        Self::Clerk,
        Self::Mechanic,
        Self::Hand,
        Self::Mill,
        Self::Barkeep,
        Self::Nurse,
        Self::Officer,
        Self::Desk,
        Self::Researcher,
    ];

    pub fn name(self) -> &'static str {
        [
            "cook",
            "clerk",
            "mechanic",
            "farm hand",
            "mill hand",
            "barkeep",
            "nurse",
            "officer",
            "office worker",
            "researcher",
        ][self as usize]
    }

    /// The least skill a boss will take.
    pub fn needs(self) -> f32 {
        [0.2, 0.05, 0.45, 0.0, 0.1, 0.15, 0.55, 0.5, 0.25, 0.6][self as usize]
    }

    /// Done with arms and back.
    pub fn by_hand(self) -> bool {
        matches!(
            self,
            Self::Cook | Self::Mechanic | Self::Hand | Self::Mill | Self::Nurse
        )
    }

    /// Cents an hour.
    pub fn wage(self) -> i64 {
        [1500, 1300, 2100, 1300, 1700, 1400, 2600, 2400, 2200, 3600][self as usize]
    }
}

/// Every one of these changes what a person does. All run from 0 to 1.
#[derive(Default, Clone, Copy, Debug)]
pub struct Nature5 {
    pub diligent: f32,
    pub hot: f32,
    pub kind: f32,
    pub honest: f32,
    pub bold: f32,
    pub social: f32,
}

/// How far people rely on somebody they do not know.
pub const STRANGER: f32 = 0.35;

/// What one person thinks of another.
#[derive(Default, Clone, Copy, Debug)]
pub struct Tie {
    pub who: Id,
    /// -1 hates, 1 loves.
    pub like: f32,
    /// 0 stranger, 1 knows them well.
    pub known: f32,
    /// In love with them, 0 to 1. Only between adults.
    pub spark: f32,
    /// The heart does not move before then: slept on it, or getting over a no.
    pub still: Time,
    /// How often it came to nothing between the two.
    pub hurts: u8,
    /// Cents this person owes the other.
    pub owes: i64,
    /// What made it so.
    pub because: EventId,
    pub friends: bool,
    pub foes: bool,
    /// How far they can be relied on, 0 to 1. Grows slowly and falls fast.
    pub trust: f32,
    /// Tired of being asked, 0 to 1. Wears off in a week or two.
    pub irked: f32,
    /// What the other did and has not been sorry for. 0 is nothing.
    pub sore: EventId,
    /// When they last ran into each other, and last fought.
    pub met: Time,
    pub fought: Time,
}

#[derive(Clone, Debug)]
pub struct Person {
    pub age: u32,
    pub nature: Nature5,
    /// Cents in the pocket.
    pub money: i64,
    /// Meals in the larder.
    pub larder: u32,
    pub home: Option<PlaceId>,
    pub weeks_owed: u32,
    /// Cents owed to the clinic and the court.
    pub bills: i64,
    pub job: Option<u32>,
    pub skill: [f32; Trade::COUNT],
    /// Seconds worked since the last pay.
    pub worked: Time,
    pub missed: u32,
    /// Where the car stands, when there is one, and whether it runs.
    pub car: Option<PlaceId>,
    pub car_broken: bool,
    /// When this person last had themselves hit for the money. 0 is never.
    pub staged: Time,
    pub lonely: f32,
    pub bored: f32,
    pub drunk: f32,
    /// Times convicted.
    pub record: u32,
    pub jailed_until: Time,
    pub ties: Vec<Tie>,
    /// Derived hot key array mirroring `ties[i].who` for the first 32 ties (zero bytes in `pack`).
    pub(crate) tie_ids: [Id; 32],
    /// Derived eviction scores mirroring `ties[0..32]` for slots whose bit in `tie_least_dirty` is 0.
    pub(crate) tie_least: [f32; 32],
    pub(crate) tie_least_dirty: u32,
    /// Weakest tie index in `0..32` when `tie_least_dirty == 0`, or `u8::MAX` if unknown.
    pub(crate) tie_min_idx: u8,
    /// Conservative derived flag: true if any tie may have `spark > 0.0` (zero bytes in `pack`).
    pub(crate) has_spark: bool,
    /// Derived cache for `memories.mood(now)`; `mood_ref < 0.0` marks invalid (zero bytes in `pack`).
    pub(crate) mood_ref: f64,
    pub(crate) mood_mem_num: f64,
    pub(crate) mood_mem_den: f64,
    pub(crate) mood_mark_num: f32,
    pub(crate) mood_mark_den: f32,
    /// Employers asked, and when.
    pub asked: Vec<(PlaceId, Time)>,
    pub begged: Time,
    pub tip: Option<PlaceId>,
    /// Driving, from 0 to 1.
    pub wheel: f32,
    /// Done with work, and paid a little every week.
    pub pension: bool,
    /// At the college until then.
    pub student: Option<Time>,
    pub memories: Memories,
    /// What this person knows, or thinks it knows, of what others did.
    pub hearsay: Hearsay,
    pub strain: Strain,
    /// Words given and not yet kept.
    pub vows: Vec<Vow>,
    /// When it last was too much, and when a friend last helped. 0 is never.
    pub broke: Time,
    pub eased: Time,
    /// Needs a wash, and needs to go, 0 to 1.
    pub grime: f32,
    pub urge: f32,
    /// How easily this person gets hooked, and on what they are (see `Vice`).
    pub prone: f32,
    pub cravings: [Craving; 2],
    pub injuries: Vec<Injury>,
    pub values: Values,
    /// What they belong to, as places in `World::circles`.
    pub circles: Vec<u32>,
    /// What few others know, their own and other people's.
    pub secrets: Vec<Secret>,
    /// When they last gave a party.
    pub hosted: Time,
    /// Wants to see nobody until then.
    pub shut_in: Time,
    /// Routines this person has grown.
    pub habits: Habits,
    pub heart: Heart,
    /// Known only of those who were born here.
    pub parents: Option<[Id; 2]>,
}

impl Person {
    /// Nobody in particular, with nothing.
    pub(crate) fn blank() -> Self {
        Self {
            age: 0,
            nature: Nature5::default(),
            money: 0,
            larder: 0,
            home: None,
            weeks_owed: 0,
            bills: 0,
            job: None,
            skill: [0.0; Trade::COUNT],
            worked: 0,
            missed: 0,
            car: None,
            car_broken: false,
            staged: 0,
            lonely: 0.0,
            bored: 0.0,
            drunk: 0.0,
            record: 0,
            jailed_until: 0,
            ties: Vec::new(),
            tie_ids: [Id::MAX; 32],
            tie_least: [0.0; 32],
            tie_least_dirty: 0,
            tie_min_idx: u8::MAX,
            has_spark: false,
            mood_ref: -1.0,
            mood_mem_num: 0.0,
            mood_mem_den: 0.0,
            mood_mark_num: 0.0,
            mood_mark_den: 0.0,
            asked: Vec::new(),
            begged: 0,
            tip: None,
            wheel: 0.0,
            pension: false,
            student: None,
            memories: Memories::default(),
            hearsay: Hearsay::default(),
            strain: Strain::default(),
            vows: Vec::new(),
            broke: 0,
            eased: 0,
            grime: 0.0,
            urge: 0.0,
            prone: 0.0,
            cravings: Default::default(),
            injuries: Vec::new(),
            values: Values::default(),
            circles: Vec::new(),
            secrets: Vec::new(),
            hosted: 0,
            shut_in: 0,
            habits: Habits::default(),
            heart: Heart::default(),
            parents: None,
        }
    }

    /// Not retired and not at the college.
    pub fn can_work(&self) -> bool {
        !self.pension && self.student.is_none()
    }

    /// Rebuilds the derived `tie_ids`, `tie_least`, and `has_spark` caches from `self.ties`.
    #[inline]
    pub(crate) fn sync_tie_cache(&mut self) {
        self.tie_ids = [Id::MAX; 32];
        self.tie_least = [0.0; 32];
        let mut has_spark = false;
        let mut min_i = 0usize;
        let mut min_sc = f32::INFINITY;
        for (i, t) in self.ties.iter().enumerate() {
            if i < 32 {
                self.tie_ids[i] = t.who;
                let sc = tie_least_score(t);
                self.tie_least[i] = sc;
                if sc.total_cmp(&min_sc).is_lt() {
                    min_sc = sc;
                    min_i = i;
                }
            }
            if t.spark > 0.0 {
                has_spark = true;
            }
        }
        self.tie_least_dirty = 0;
        self.tie_min_idx = if self.ties.len() >= 32 {
            min_i as u8
        } else {
            u8::MAX
        };
        self.has_spark = has_spark;
    }

    #[inline]
    pub(crate) fn update_tie_least(&mut self, i: usize) {
        if i < 32 {
            let sc = tie_least_score(&self.ties[i]);
            let old = self.tie_least[i];
            let bit = 1u32 << i;
            let was_dirty = (self.tie_least_dirty & bit) != 0;
            self.tie_least[i] = sc;
            self.tie_least_dirty &= !bit;
            let mi = self.tie_min_idx as usize;
            if mi < 32 {
                if self.tie_least_dirty != 0 {
                    self.tie_min_idx = u8::MAX;
                } else if i == mi {
                    if was_dirty || sc.total_cmp(&old).is_gt() {
                        self.tie_min_idx = u8::MAX;
                    }
                } else {
                    let ord = sc.total_cmp(&self.tie_least[mi]);
                    if ord.is_lt() || (ord.is_eq() && i < mi) {
                        self.tie_min_idx = i as u8;
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn invalidate_mood(&mut self) {
        self.mood_ref = -1.0;
    }

    /// Cached equivalent of `self.memories.mood(now)`: 0 `exp()` when `now == mood_ref`,
    /// 1 `exp()` when `now > mood_ref`, and 0 heap derefs on cache hits.
    #[inline]
    pub(crate) fn mood_cached(&mut self, now: f64) -> f32 {
        const MEM_TAU: f64 = 21.0 * DAY as f64;
        if self.memories.list.is_empty() && self.memories.marks.is_empty() {
            return 0.0;
        }
        if self.mood_ref >= 0.0 && now >= self.mood_ref {
            let decay = if now == self.mood_ref {
                1.0
            } else {
                (-(now - self.mood_ref) / MEM_TAU).exp()
            };
            let sum = self.mood_mem_num * decay + f64::from(self.mood_mark_num);
            let all = self.mood_mem_den * decay + f64::from(self.mood_mark_den);
            return (sum / (all + 0.5)) as f32;
        }
        let mut m_num = 0.0f64;
        let mut m_den = 0.0f64;
        for m in &self.memories.list {
            let w = f64::from(m.strength) * (-(now - m.when).max(0.0) / MEM_TAU).exp();
            m_num += f64::from(m.feel) * w;
            m_den += w;
        }
        let mut k_num = 0.0f32;
        let mut k_den = 0.0f32;
        for m in &self.memories.marks {
            k_num += m.feel * 0.1;
            k_den += 0.1;
        }
        self.mood_ref = now;
        self.mood_mem_num = m_num;
        self.mood_mem_den = m_den;
        self.mood_mark_num = k_num;
        self.mood_mark_den = k_den;
        ((m_num + f64::from(k_num)) / (m_den + f64::from(k_den) + 0.5)) as f32
    }

    pub fn tie(&self, who: Id) -> Option<&Tie> {
        self.tie_idx(who).map(|i| &self.ties[i])
    }

    pub fn likes(&self, who: Id) -> f32 {
        self.tie(who).map_or(0.0, |t| t.like)
    }

    #[inline]
    pub(crate) fn tie_idx(&self, who: Id) -> Option<usize> {
        let n = self.ties.len();
        if n <= 32 {
            self.tie_ids[..n].iter().position(|&id| id == who)
        } else {
            self.ties.iter().position(|t| t.who == who)
        }
    }

    /// Makes room by forgetting the one who matters least, returning `(slot, evicted)`.
    #[inline]
    pub(crate) fn tie_mut_idx_ev(&mut self, who: Id) -> (usize, bool) {
        match self.tie_idx(who) {
            Some(i) => (i, false),
            None => {
                let new = Tie {
                    who,
                    like: 0.0,
                    known: 0.0,
                    spark: 0.0,
                    still: 0,
                    hurts: 0,
                    owes: 0,
                    because: 0,
                    friends: false,
                    foes: false,
                    trust: STRANGER,
                    irked: 0.0,
                    sore: 0,
                    met: 0,
                    fought: 0,
                };
                let len = self.ties.len();
                if len < 32 {
                    self.ties.push(new);
                    self.tie_ids[len] = who;
                    self.tie_least[len] = 0.0;
                    self.tie_least_dirty &= !(1u32 << len);
                    self.tie_min_idx = u8::MAX;
                    (len, false)
                } else {
                    let best_i = if len == 32 {
                        let mut dirty = self.tie_least_dirty;
                        if dirty != 0 {
                            while dirty != 0 {
                                let i = dirty.trailing_zeros() as usize;
                                dirty &= dirty - 1;
                                self.tie_least[i] = tie_least_score(&self.ties[i]);
                            }
                            self.tie_least_dirty = 0;
                            self.tie_min_idx = u8::MAX;
                        }
                        if (self.tie_min_idx as usize) < 32 {
                            self.tie_min_idx as usize
                        } else {
                            let mut bi = 0usize;
                            let mut bs = self.tie_least[0];
                            for (i, &sc) in self.tie_least.iter().enumerate().skip(1) {
                                if sc.total_cmp(&bs).is_lt() {
                                    bs = sc;
                                    bi = i;
                                }
                            }
                            bi
                        }
                    } else {
                        let mut bi = 0usize;
                        let mut bs = tie_least_score(&self.ties[0]);
                        for (i, t) in self.ties.iter().enumerate().skip(1) {
                            let sc = tie_least_score(t);
                            if sc.total_cmp(&bs).is_lt() {
                                bs = sc;
                                bi = i;
                            }
                        }
                        bi
                    };
                    self.ties[best_i] = new;
                    if len == 32 {
                        let bs = self.tie_least[best_i];
                        self.tie_ids[best_i] = who;
                        self.tie_least[best_i] = 0.0;
                        self.tie_min_idx = if 0.0f32.total_cmp(&bs).is_le() {
                            best_i as u8
                        } else {
                            u8::MAX
                        };
                    } else if best_i < 32 {
                        self.tie_ids[best_i] = who;
                        self.tie_least[best_i] = 0.0;
                        self.tie_min_idx = u8::MAX;
                    }
                    (best_i, true)
                }
            }
        }
    }

    /// Makes room by forgetting the one who matters least, returning its slot.
    #[inline]
    pub(crate) fn tie_mut_idx(&mut self, who: Id) -> usize {
        self.tie_mut_idx_ev(who).0
    }

    /// Makes room by forgetting the one who matters least.
    pub fn tie_mut(&mut self, who: Id) -> &mut Tie {
        let i = self.tie_mut_idx(who);
        if i < 32 {
            self.tie_least_dirty |= 1u32 << i;
            self.tie_min_idx = u8::MAX;
        }
        &mut self.ties[i]
    }

    /// How close to having nothing, from 0 (weeks in hand) to 1 (broke).
    pub fn poor(&self) -> f32 {
        let days = self.money as f32 / 4200.0;
        1.0 - (days / 9.0).clamp(0.0, 1.0)
    }
}

#[inline]
fn tie_least_score(t: &Tie) -> f32 {
    t.known + t.like.abs() * 2.0 + t.spark * 4.0 + if t.owes > 0 { 5.0 } else { 0.0 }
}

/// One post at one employer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    pub place: PlaceId,
    pub trade: Trade,
    /// Hour the shift starts, and how many hours it lasts.
    pub start: u32,
    pub hours: u32,
    /// Bit 0 is Monday.
    pub days: u8,
    pub holder: Option<Id>,
    /// Working day last settled.
    pub(crate) settled: u32,
}

impl Job {
    /// The shift that is on now or next, as start and end times.
    #[inline]
    pub fn shift(&self, now: Time) -> (Time, Time) {
        let mask = u32::from(self.days & 0x7f);
        if mask == 0 {
            return (Time::MAX, Time::MAX);
        }
        let today = now / DAY;
        let sec = now % DAY;
        let start_sec = self.start * HOUR;
        let dur_sec = self.hours * HOUR;
        let end_sec = start_sec + dur_sec;
        let first_d = today.saturating_sub(1);
        let span = today + 9 - first_d;
        let skip = if today > 0 {
            u32::from(end_sec <= DAY + sec) + u32::from(end_sec <= sec)
        } else {
            u32::from(end_sec <= sec)
        };
        let week = mask | (mask << 7) | (mask << 14);
        let rem = span - skip;
        let bits = (week >> ((first_d + skip) % 7)) & ((1u32 << rem) - 1);
        if bits == 0 {
            return (Time::MAX, Time::MAX);
        }
        let d = first_d + skip + bits.trailing_zeros();
        let start = d * DAY + start_sec;
        (start, start + dur_sec)
    }

    /// The last shift that ended at or before now.
    pub fn last_shift(&self, now: Time) -> Option<(Time, Time)> {
        let today = now / DAY;
        (today.saturating_sub(8)..=today)
            .rev()
            .filter(|d| self.days >> (d % 7) & 1 == 1)
            .map(|d| {
                (
                    d * DAY + self.start * HOUR,
                    d * DAY + (self.start + self.hours) * HOUR,
                )
            })
            .find(|s| s.1 <= now)
    }
}

/// A shop, mill or office that employs people.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Firm {
    pub place: PlaceId,
    pub boss: Option<Id>,
    pub cash: i64,
    /// Paid for by the town.
    pub public: bool,
    /// Boarded up after a robbery until then.
    pub shut_until: Time,
    /// Orders are down and nobody is taken on until then.
    pub slack_until: Time,
    /// The guild is out until then. 0 is no strike.
    pub strike_until: Time,
    /// What the guild has won on top of the usual wage, as a share.
    pub raise: f32,
}

impl Firm {
    /// Can pay the first wages of somebody new.
    pub fn hires(&self, now: Time) -> bool {
        self.public || self.cash > 60_000 && self.slack_until <= now
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Carcass {
    pub place: PlaceId,
    pub pos: Vec2,
    pub of: Id,
    pub meat: f32,
    pub since: Time,
    pub event: EventId,
}

/// A crime somebody told the police about.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Case {
    pub crime: EventId,
    pub town: u16,
    pub place: PlaceId,
    /// Who did it, and whether the police know.
    pub who: Id,
    pub known: bool,
    pub looked: bool,
    pub officer: Option<Id>,
    pub tries: u32,
    pub open: bool,
    /// Days in jail and cents to pay.
    pub days: f32,
    pub fine: i64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn first_min_idx(ties: &[Tie]) -> usize {
        let mut bi = 0usize;
        let mut bs = tie_least_score(&ties[0]);
        for (i, t) in ties.iter().enumerate().skip(1).take(31) {
            let sc = tie_least_score(t);
            if sc.total_cmp(&bs).is_lt() {
                bs = sc;
                bi = i;
            }
        }
        bi
    }

    fn assert_tie_cache_invariants(p: &Person) {
        let n = p.ties.len().min(32);
        for i in 0..n {
            assert_eq!(p.tie_ids[i], p.ties[i].who, "tie_ids[{i}] mismatch");
            if (p.tie_least_dirty & (1u32 << i)) == 0 {
                assert_eq!(
                    p.tie_least[i].to_bits(),
                    tie_least_score(&p.ties[i]).to_bits(),
                    "tie_least[{i}] stale"
                );
            }
        }
        if p.tie_min_idx != u8::MAX {
            assert_eq!(p.tie_least_dirty, 0, "tie_min_idx set while dirty != 0");
            assert!(p.ties.len() >= 32, "tie_min_idx set with len < 32");
            assert_eq!(
                p.tie_min_idx as usize,
                first_min_idx(&p.ties),
                "tie_min_idx mismatch"
            );
        }
    }

    #[test]
    fn tie_min_idx_tracks_weakest_across_32_tie_churn_and_evictions() {
        let mut p = Person::blank();
        for id in 0..32u32 {
            let (slot, evicted) = p.tie_mut_idx_ev(id);
            assert_eq!(slot, id as usize);
            assert!(!evicted);
            let t = &mut p.ties[slot];
            t.known = 1.0 + ((id * 7) % 11) as f32 * 0.25;
            t.like = if id % 3 == 0 { -0.5 } else { 0.4 };
            t.spark = if id == 5 { 0.8 } else { 0.0 };
            t.owes = if id == 12 { 100 } else { 0 };
            p.update_tie_least(slot);
            assert_tie_cache_invariants(&p);
        }

        // Indebted tie (slot 12, owes > 0 adds +5.0) must never be the weakest.
        assert_ne!(first_min_idx(&p.ties), 12);

        // Full sync populates tie_min_idx accurately.
        p.sync_tie_cache();
        assert_eq!(p.tie_min_idx as usize, first_min_idx(&p.ties));
        assert_tie_cache_invariants(&p);

        // Lower a higher index (not indebted slot 12) to tie the current minimum — first index must win.
        let min_i = first_min_idx(&p.ties);
        let target_sc = tie_least_score(&p.ties[min_i]);
        let higher = (min_i + 1..32).find(|&i| i != 12).expect("higher non-12 slot");
        p.ties[higher].known = target_sc;
        p.ties[higher].like = 0.0;
        p.ties[higher].spark = 0.0;
        p.ties[higher].owes = 0;
        p.update_tie_least(higher);
        assert_tie_cache_invariants(&p);
        assert_eq!(first_min_idx(&p.ties), min_i);

        // Update current minimum upward to invalidate tie_min_idx, then evict.
        p.ties[min_i].known = 20.0;
        p.update_tie_least(min_i);
        assert_eq!(p.tie_min_idx, u8::MAX);
        assert_tie_cache_invariants(&p);

        let expected_victim = first_min_idx(&p.ties);
        let victim_who = p.ties[expected_victim].who;
        let (slot, evicted) = p.tie_mut_idx_ev(1000);
        assert!(evicted);
        assert_eq!(slot, expected_victim);
        assert!(p.tie(victim_who).is_none());
        assert_eq!(p.tie_min_idx as usize, slot);
        assert_tie_cache_invariants(&p);

        // Churn 120 mixed updates, dirty tie_mut calls, and evictions.
        let mut x = 0x1234_5678u32;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for step in 0..120u32 {
            match step % 4 {
                0 => {
                    // Insert a brand-new id causing eviction of the exact weakest slot.
                    let victim = first_min_idx(&p.ties);
                    let new_id = 2000 + step;
                    let (ev_slot, evicted) = p.tie_mut_idx_ev(new_id);
                    assert!(evicted);
                    assert_eq!(ev_slot, victim, "step {step}: wrong eviction slot");
                    // Keep some new entries weak (0.0) and raise others (always below indebted tie 12).
                    if step % 8 == 0 {
                        let t = &mut p.ties[ev_slot];
                        t.known = (next() % 6) as f32 * 0.4;
                        t.like = ((next() % 7) as f32 - 3.0) * 0.2;
                        t.spark = if next() % 7 == 0 { 0.5 } else { 0.0 };
                        t.owes = 0;
                        p.update_tie_least(ev_slot);
                    }
                }
                1 => {
                    // Mutate via tie_mut (marks dirty bit and clears tie_min_idx).
                    let existing = p.ties[(next() as usize) % 32].who;
                    if existing == 12 {
                        continue;
                    }
                    let t = p.tie_mut(existing);
                    t.known = (next() % 6) as f32 * 0.3;
                    t.like = ((next() % 7) as f32 - 3.0) * 0.2;
                    assert_eq!(p.tie_min_idx, u8::MAX);
                }
                2 => {
                    // Update a random slot cleanly via tie_mut_idx + update_tie_least.
                    let existing = p.ties[(next() as usize) % 32].who;
                    if existing == 12 {
                        continue;
                    }
                    let s = p.tie_mut_idx(existing);
                    let t = &mut p.ties[s];
                    t.known = (next() % 5) as f32 * 0.25;
                    t.spark = if next() % 5 == 0 { 0.7 } else { 0.0 };
                    p.update_tie_least(s);
                }
                _ => {
                    // Force a dirty flush via eviction while multiple bits may be dirty.
                    let victim = first_min_idx(&p.ties);
                    let new_id = 5000 + step;
                    let (ev_slot, evicted) = p.tie_mut_idx_ev(new_id);
                    assert!(evicted);
                    assert_eq!(ev_slot, victim, "step {step}: dirty-flush wrong victim");
                }
            }
            assert_tie_cache_invariants(&p);
        }

        // Indebted tie (who == 12) must have survived the entire churn.
        assert!(p.tie(12).is_some());
    }

    fn naive_shift(j: &Job, now: Time) -> (Time, Time) {
        let today = now / DAY;
        for d in today.saturating_sub(1)..today + 9 {
            if j.days >> (d % 7) & 1 == 1 {
                let start = d * DAY + j.start * HOUR;
                let end = start + j.hours * HOUR;
                if end > now {
                    return (start, end);
                }
            }
        }
        (Time::MAX, Time::MAX)
    }

    #[test]
    fn job_shift_handles_midnight_and_weekend_wraparound() {
        let make_job = |days: u8, start: u32, hours: u32| Job {
            place: 0,
            trade: Trade::Clerk,
            start,
            hours,
            days,
            holder: None,
            settled: 0,
        };

        // Empty schedule.
        assert_eq!(make_job(0, 9, 8).shift(0), (Time::MAX, Time::MAX));
        assert_eq!(make_job(0x80, 9, 8).shift(DAY * 3), (Time::MAX, Time::MAX));

        // Explicit Sunday overnight shift wrapping across week boundary into Monday.
        let sun_night = make_job(1 << 6, 22, 8); // Sun 22:00 -> Mon 06:00
        let sun_23 = 6 * DAY + 23 * HOUR;
        assert_eq!(sun_night.shift(sun_23), (6 * DAY + 22 * HOUR, 7 * DAY + 6 * HOUR));
        let mon_0559 = 7 * DAY + 5 * HOUR + 59 * MINUTE;
        assert_eq!(sun_night.shift(mon_0559), (6 * DAY + 22 * HOUR, 7 * DAY + 6 * HOUR));
        let mon_0600 = 7 * DAY + 6 * HOUR;
        assert_eq!(sun_night.shift(mon_0600), (13 * DAY + 22 * HOUR, 14 * DAY + 6 * HOUR));

        // Exhaustive parity vs naive reference across wraparound masks, hours, and boundaries.
        let masks = [0b000_0000u8, 0b001_1111, 0b110_0000, 0b100_0001, 0b010_0000, 0b111_1111];
        let schedules = [(0, 8), (9, 8), (18, 8), (22, 8), (23, 2), (0, 24), (18, 24)];
        let days = [0u32, 1, 5, 6, 7, 13, 14, 144];
        let secs = [
            0u32,
            HOUR - 1,
            HOUR,
            2 * HOUR - 1,
            2 * HOUR,
            6 * HOUR - 1,
            6 * HOUR,
            17 * HOUR,
            18 * HOUR,
            22 * HOUR,
            23 * HOUR,
            DAY - 1,
        ];
        for &mask in &masks {
            for &(start, hours) in &schedules {
                let job = make_job(mask, start, hours);
                for &d in &days {
                    for &s in &secs {
                        let now = d * DAY + s;
                        assert_eq!(
                            job.shift(now),
                            naive_shift(&job, now),
                            "mask={mask:#09b} start={start} hours={hours} day={d} sec={s}"
                        );
                    }
                }
            }
        }
    }
}
