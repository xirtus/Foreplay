// SPDX-License-Identifier: MPL-2.0
//! Motorcycles, a scooter and bicycles, made of their real parts like the cars.
//!
//! The front axle is at `z = 0` and the bike stands upright on `y = 0`. Every one of them says
//! where its rider goes ([`Fit`]), and which of its parts turn with the bars.

use crate::kit::Car;

mod kit;
mod moto;
mod pedal;
pub use kit::Fit;

/// One of the two-wheelers.
#[derive(Clone, Copy, Debug)]
pub struct Cycle {
    /// Its parts, finish, weight and how it goes. `drives` counts the rider's weight nowhere.
    pub car: Car,
    pub fit: Fit,
    pub ways: Ways,
}

/// What holds it up when nobody does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stand {
    /// Nothing: it is laid on its side.
    None,
    /// A leg on the left.
    Side,
    /// It stands upright.
    Centre,
}

/// How it is parked and ridden.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ways {
    pub stand: Stand,
    /// Made for rough ground: its rider stands up on the pegs there.
    pub dirt: bool,
    /// Turns of the rear wheel for one of the cranks, in the gear it starts in.
    pub turns: Option<f32>,
    /// No freewheel: the cranks go round whenever the wheel does.
    pub fixed: bool,
}

/// What a part moves with while the bike is ridden.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Goes {
    Frame,
    /// Turns with the bars, above the springs.
    Bars,
    /// Turns with the bars and goes up and down with the front wheel.
    FrontWheel,
    /// Turns round with the front wheel as well.
    FrontSpin,
    /// Goes up and down with the front wheel and does not turn with the bars: the arm of a bike
    /// that is steered in the hub.
    FrontArm,
    /// Goes up and down with the rear wheel.
    RearWheel,
    RearSpin,
    /// Goes round with the cranks.
    Cranks,
    /// Goes round with them and stays level under the foot.
    PedalLeft,
    PedalRight,
}

impl Goes {
    pub const ALL: [Self; 10] = [Self::Frame, Self::Bars, Self::FrontWheel, Self::FrontSpin, Self::FrontArm, Self::RearWheel, Self::RearSpin, Self::Cranks, Self::PedalLeft, Self::PedalRight];

    /// Is it one of the pedals, and the left one?
    #[must_use]
    pub fn pedal(self) -> Option<bool> {
        match self {
            Self::PedalLeft => Some(true),
            Self::PedalRight => Some(false),
            _ => None,
        }
    }

    /// Which of them the part `name` goes with, seen at `x` (left positive).
    #[must_use]
    pub fn of(name: &str, x: f32) -> Self {
        let starts = |words: &[&str]| words.iter().any(|w| name.starts_with(w));
        let has = |words: &[&str]| words.iter().any(|w| name.contains(w));
        if starts(&["pedal"]) {
            return if x > 0.0 { Self::PedalLeft } else { Self::PedalRight };
        }
        if starts(&["cranks", "chain wheel", "bottom bracket axle"]) {
            return Self::Cranks;
        }
        let spins = has(&["wheel", "tyre", "white wall", "beads", "hub ring", "disc"]) && !has(&["cover plates", "disc cover"]);
        if starts(&["front swing arm", "front rod"]) {
            return Self::FrontArm;
        }
        if starts(&["front "]) {
            return match () {
                () if has(&["derailleur"]) => Self::Frame,
                () if has(&["number plate"]) => Self::Bars,
                () if spins => Self::FrontSpin,
                () => Self::FrontWheel,
            };
        }
        if starts(&["fork slider", "fork foot", "fork leg", "fork lug", "fork guard", "fork disc", "fork calliper", "fork rocker", "fork ends", "fork seal", "fork wiper"]) {
            return Self::FrontWheel;
        }
        if starts(&["fork", "bar ", "handlebar", "headlamp", "stem"]) {
            return Self::Bars;
        }
        if starts(&["rear wheel", "rear tyre", "rear white wall", "rear beads", "rear hub ring", "rear sprocket", "rear cog"]) {
            return Self::RearSpin;
        }
        if starts(&["swing arm", "engine swing arm", "rear axle", "rear brake", "rear calliper", "chain guide", "chain slider"]) {
            return Self::RearWheel;
        }
        Self::Frame
    }
}

impl Cycle {
    /// The two-wheeler of this name.
    #[must_use]
    pub fn named(name: &str) -> Option<&'static Self> {
        CYCLES.iter().find(|c| c.car.name == name)
    }

    /// Goes by the rider's legs?
    #[must_use]
    pub fn pedalled(&self) -> bool {
        self.fit.cranks.is_some()
    }

    /// Cylinders that fire: none where legs or a battery do the work.
    #[must_use]
    pub fn cylinders(&self) -> u8 {
        match self.car.name {
            _ if self.pedalled() => 0,
            "zibeline" | "grosgrain" => 0,
            "barathea" | "shantung" | "sarcenet" | "ottoman" => 4,
            "drill" | "percale" | "tricot" => 1,
            _ => 2,
        }
    }
}

macro_rules! shed {
    ($($bike:ident)*) => {
        $(pub mod $bike;)*
        /// Every two-wheeler that can be built.
        pub const CYCLES: &[Cycle] = &[$($bike::CYCLE),*];
        /// The files they come from.
        pub(crate) const SOURCES: &[&str] = &[include_str!("kit.rs"), include_str!("moto.rs"), include_str!("pedal.rs"), $(include_str!(concat!(stringify!($bike), ".rs"))),*];
    };
}

// A new one is a file of its own and its name here.
shed! {
    jersey drill dupioni fringe cheviot percale voile cambric shantung barathea bullion batiste tricot habotai moire bengaline marquisette sarcenet ottoman zibeline grosgrain
}
