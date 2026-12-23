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

impl Cycle {
    /// Does this part turn with the bars?
    #[must_use]
    pub fn steers(name: &str) -> bool {
        ["front ", "fork", "bar ", "handlebar", "headlamp", "stem"].iter().any(|w| name.starts_with(w))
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
    jersey drill dupioni fringe cheviot percale voile cambric shantung barathea bullion batiste tricot habotai moire
}
