// SPDX-License-Identifier: MPL-2.0
//! Vehicles made of their real parts.

#![allow(clippy::needless_range_loop)] // corners of triangles read best by number
#![allow(clippy::approx_constant)] // a place 3.14 m behind the nose is not pi

pub mod afar;
pub mod coarse;
mod cockpit;
pub mod cycles;
pub mod deck;
pub mod duffel;
mod fascia;
pub mod heavy;
pub(crate) mod family;
pub mod kit;
pub mod lab;
pub mod live;
pub(crate) mod farm;
pub(crate) mod ranch;
pub(crate) mod outfit;
mod poplin_cabin;
pub mod rig;
pub(crate) mod saloon;
pub mod shape;
pub mod solver;
pub mod plush;
pub mod stitch;
pub mod strip;
pub(crate) mod running;
pub mod tailor;
pub mod trace;
pub mod vehicle;
pub(crate) mod wedge;
pub(crate) mod chassis;
pub(crate) mod damask_cabin;
pub(crate) mod muscle;
pub(crate) mod hardtop;
pub(crate) mod spider;
pub(crate) mod switchgear;
pub(crate) mod works;

macro_rules! garage {
    ($($car:ident)*) => {
        $(pub mod $car;)*
        /// Every car that can be built.
        pub const CARS: &[kit::Car] = &[$($car::CAR),*];
        /// The files they come from: a worked-out car that was kept is good until one changes.
        pub(crate) const SOURCES: &[&str] = &[$(include_str!(concat!(stringify!($car), ".rs"))),*];
    };
}

// A new car is a file of its own and its name here. How to make one: MAKING_A_CAR.md
garage! {
    roadster
    brocade
    corduroy
    taffeta
    poplin
    calico
    twill
    twill_v2
    georgette
    chenille
    canvas
    canvas_v2
    challis
    dimity
    dimity_v2
    seersucker
    seersucker_v2
    tweed
    tweed_v2
    gabardine
    flannel
    flannel_v2
    muslin
    chambray
    cashmere
    crinoline
    serge
    loden
    burlap
    ripstop
    chiffon
    chiffon_v2
    lame
    lame_v2
    tulle
    tulle_v2
    organdy
    organdy_v2
    worsted
    nankeen
    hopsack
    buckram
    gauze
    damask
    damask_v2
    damask_time
    denim
    denim_v2
    gingham
    gingham_v2
    paisley
    paisley_v2
    velvet
    velvet_v2
    charmeuse
    charmeuse_v2
    houndstooth
    houndstooth_v2
    melton
    melton_v2
    madras
    madras_v2
    batik
    batik_v2
    moleskin
    sharkskin
    jacquard
    tartan
    chintz
    velour
    cretonne
    whipcord
    pashmina
    pongee
}

/// One vehicle with its gear part way out: `k` = 0 stowed, 1 at work.
pub type Pose = fn(f32) -> (Vec<kit::Piece>, Vec<rig::Fix>);

/// Vehicles with gear that moves, by name.
pub const GEAR: &[(&str, Pose)] = &[("nankeen", nankeen::build), ("hopsack", hopsack::build), ("buckram", buckram::build), ("gauze", gauze::build)];
