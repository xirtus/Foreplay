// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How dolphins, whales, sharks and bony fishes swim.
//!
//! The speed is not given, it is earned: a beat of the tail pushes as hard as
//! its rate and its swing allow, water holds the body back, and what is left
//! makes it faster. To sprint an animal therefore has to do what a real one
//! does, beat faster and throw more of its back into every stroke, until the
//! speed has caught up and the swing falls back to the ordinary fifth of its
//! length. Dolphins push mostly on the way down, and glide between kicks.
//!
//! The midline is the one that was filmed, at a few places from the snout to
//! the tail ([`Mark`]); the joints are laid along it. The tail fin itself is
//! turned to meet the water at a working angle.
//!
//! Measured, unless a constant says "a guess":
//! * bottlenose dolphin, orca, beluga: beats, swing, pitch of the flukes, Strouhal
//!   number: Fish 1993 (doi 10.1242/jeb.185.1.179), Fish 1998 (doi
//!   10.1242/jeb.201.20.2867), Rohr and Fish 2004 (doi 10.1242/jeb.00948);
//!   what snout, flipper and peduncle do: Fish, Peacock and Rohr 2003 (doi
//!   10.1111/j.1748-7692.2003.tb01318.x).
//! * a dolphin's sprint, 5.0 to 8.7 m/s in 0.7 s, bent 52 degrees down and 30
//!   up: Tanaka and others 2019 (doi 10.1371/journal.pone.0210860).
//! * blue whale: Gough and others 2021 (doi 10.1242/jeb.237586).
//! * orca and sperm whale in the sea, 1.4 and 1.6 m/s: Sato and others 2007
//!   (doi 10.1098/rspb.2006.0005).
//! * humpback: Gough and others 2019 (doi 10.1242/jeb.204172).
//! * whale shark: Cade and others 2020 (doi 10.1242/jeb.224402).
//! * white shark: 0.4 beats a second going up slowly, up to 2.5 before a
//!   breach at 6.5 m/s: Semmens and others 2019 (doi
//!   10.1007/s00227-019-3542-0); 0.94 m/s for hours: Watanabe and others 2019
//!   (doi 10.1242/jeb.185603).
//! * leopard shark: Donley and Shadwick 2003 (doi 10.1242/jeb.00206).
//! * blacktip shark: Porter and others 2020 (doi 10.3390/drones4040078).
//! * how far each part of a fish swings, 44 kinds: Di Santo and others 2021
//!   (doi 10.1073/pnas.2113206118).
//! * trout, with what size does to its beats: Webb, Kostecki and Stevens 1984
//!   (doi 10.1242/jeb.109.1.77).
//! * yellowfin tuna: Dewar and Graham 1994 (doi 10.1242/jeb.192.1.45).
//! * eel: Tytell and Lauder 2004 (doi 10.1242/jeb.00968).
//! * sailfish: Svendsen and others 2016 (doi 10.1242/bio.019919).
//! * sunfish: Watanabe and Sato 2008 (doi 10.1371/journal.pone.0003446).
//! * flatfishes: plaice, near the ground and above it, Webb 2002 (doi
//!   10.1242/jeb.205.14.2125); bastard halibut in the sea, Takagi and others
//!   2010 (J. Exp. Mar. Biol. Ecol.); young flounders, van Oostveen 2003
//!   (thesis, Groningen).
//! * deep-sea anglerfishes, filmed from submarines: Luck and Pietsch 2008 (doi
//!   10.1643/CE-07-075); 2026 (doi 10.1016/j.dsr.2026.104779).
//! * breast fins and the change to the tail: striped surfperch, Cannas and
//!   others 2006 (doi 10.1111/j.1095-8649.2006.01225.x); fins as wings: bird
//!   wrasse, Walker and Westneat 1997 (doi 10.1242/jeb.200.11.1549).

use bevy_math::{FloatExt as _, Quat, Vec2, Vec3, vec2};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// A place on the midline: how far back from the snout (in lengths), how far
/// it swings against the tip of the tail, and how far its swing is ahead of
/// that tip's, in degrees.
pub type Mark = (f32, f32, f32);

/// How a kind swims. Lengths are its own length, from snout to tail tip.
#[derive(Clone, Copy, Debug)]
pub struct Way {
    /// The tail beats up and down, not from side to side.
    pub rises: bool,
    /// Beats a second at speeds in lengths a second, rising in both.
    pub beats: &'static [Vec2],
    /// The swing of the tail tip from end to end, at ease and at its hardest.
    pub swing: [f32; 2],
    /// The midline at ease and at its hardest.
    pub line: [&'static [Mark]; 2],
    /// Speed lost to the water: this times speed squared over length.
    pub drag: f32,
    /// How much of the way the water comes the tail fin turns to follow; 0 for a
    /// tail that ends without one, and goes on with the wave of the body.
    pub feather: f32,
    /// That fin is long, and beats by its middle, not its tip.
    pub trails: bool,
    /// How much more the way down pushes than the way up, 0 to 1, at ease and
    /// at its hardest.
    pub down: [f32; 2],
    /// How far a sprint curls it towards its belly, all joints together.
    pub curl: f32,
    /// The most it gains in a sprint, metres a second each second.
    pub strong: f32,
    /// Beats a few times, then glides.
    pub glides: bool,
    /// How far it leans into its hardest turn, like an aeroplane.
    pub bank: f32,
    /// How far its spine bends in a turn, all joints together.
    pub supple: f32,
    /// How many times faster it can turn when it must.
    pub snap: f32,
    /// How soon its body answers, a second.
    pub quick: f32,
    /// Beats a second that a small one adds at every speed: for one of a
    /// metre, and the power of its length by which they fall.
    pub small: [f32; 2],
    /// One that rows with its breast fins and keeps its tail for haste.
    pub oars: Option<Oars>,
    /// How it goes in its own time: a deep kick or two, then a long glide.
    pub loose: Option<Loose>,
    /// How far it is rolled to its left all its life, in radians: a quarter
    /// turn is a flatfish with its left side up, whose tail then beats up and
    /// down in the world.
    pub lies: f32,
    /// How far its nose points above the way it goes, in radians.
    pub nose: f32,
    /// Flesh that hangs loose on few bones, and a mouth that is never still.
    pub soft: Option<Soft>,
}

/// A soft body: what moves on it besides its spine and its fins.
#[derive(Clone, Copy, Debug)]
pub struct Soft {
    /// Seconds from breath to breath: the shortest and the longest.
    pub breath: [f32; 2],
    /// How far its jaw is let down, in radians: at rest, at the height of a
    /// breath, and when it gapes.
    pub jaw: [f32; 3],
    /// The furthest its tail curls to one side while it drifts, all joints
    /// together, in radians.
    pub curls: f32,
    /// How far the lure on its brow swings, in radians.
    pub lure: f32,
}

/// How the soft parts of a body are at one moment. Angles are in radians,
/// shares go from 0 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Flesh {
    /// How far the jaw is let down.
    pub jaw: f32,
    /// How far the gill covers stand out, and how full the throat is.
    pub gills: f32,
    pub throat: f32,
    /// How far loose flesh hangs behind when the body rolls, to its left.
    pub sags: f32,
    /// The outer half of the back fin and of the tail fin, to the left.
    pub back_fin: f32,
    pub tail_fin: f32,
    /// The root of the lure and its upper half: ahead, and to the left.
    pub lure: [Vec2; 2],
}

/// Where a soft body is in all that.
#[derive(Clone, Copy, Debug, Default)]
struct Slack {
    /// Seconds that it has lived, and of its breath, 0 to 1.
    time: f32,
    breath: f32,
    /// Seconds this breath takes.
    takes: f32,
    /// Seconds until it gapes, and that it still does.
    waits: f32,
    gapes: f32,
    /// How wide it gapes, on its way there and there.
    wide: [f32; 2],
    /// How far its tail should curl, on its way there and there.
    curl: [f32; 3],
    /// The roll that its loose flesh has, and how fast that changes.
    hangs: f32,
    swings: f32,
    was: bool,
}

/// A deep, slow kick that takes the whole body along: the chest points up and
/// then down with it, and the trunk goes where the chest points.
#[derive(Clone, Copy, Debug)]
pub struct Loose {
    /// Beats a second in a kick.
    pub beats: f32,
    /// How far the tail tip goes from top to bottom, in lengths.
    pub swing: f32,
    /// The midline of such a kick.
    pub line: &'static [Mark],
    /// How much further it bends towards its belly than towards its back, all
    /// joints together, in radians.
    pub arch: f32,
    /// It kicks again when it is down to this share of the speed it wants.
    pub again: f32,
}

/// How breast fins row.
#[derive(Clone, Copy, Debug)]
pub struct Oars {
    /// Strokes a second at rest, for one of a metre; the power of its length
    /// by which they fall; and how many more each length a second takes.
    pub beats: [f32; 3],
    /// Lengths a second from which the tail has to help.
    pub most: f32,
    /// They beat up and down like wings, 1, or row back and forth, 0.
    pub wings: f32,
    /// How far they swing to each side of their middle, in radians.
    pub reach: f32,
    /// Left and right by turns, not together.
    pub turns: bool,
    /// It rows for a while, then drifts with its fins held out.
    pub drifts: Option<Drifts>,
}

/// One that saves its strength: spells of rowing and spells of nothing.
#[derive(Clone, Copy, Debug)]
pub struct Drifts {
    /// Seconds that it rows, and that it drifts, in the mean.
    pub spells: [f32; 2],
    /// How far each stroke rolls it to one side, in radians.
    pub rolls: f32,
    /// How far its tail sweeps along with the strokes, against its swing at
    /// ease.
    pub tail: f32,
}

/// A bottlenose dolphin that swims past a reef at its ease: two kicks measured
/// with Rushes, 41 pictures each, to 0.01 of its length, with how far it was
/// turned away from the camera (51 to 5 degrees) taken out. Its chest points 12
/// degrees up and 12 down, and the piece before the peduncle 32 up and 36 down.
/// The film has the middle of the flukes; from there to their tip the line goes
/// on as it came, which is a guess. That gives a swing of 0.28; with joints as
/// stiff as ours it takes 0.375 to bend the body and throw the tail as far.
const DOLPHIN_EASE: &[Mark] = &[
    (0.0, 0.497, -39.6),
    (0.325, 0.218, -74.9),
    (0.563, 0.180, 165.2),
    (0.776, 0.266, 96.4),
    (0.902, 0.617, 28.8),
    (0.97, 0.864, 6.0),
    (1.0, 1.0, 0.0),
];

const DOLPHIN_LINE: [&[Mark]; 2] = [
    // Snout nearly in step with the flukes, the flippers a quarter of a beat
    // behind and hardly moving, the peduncle ahead. The back bends in a long
    // round curve: where it is lowest, it is flat.
    &[
        (0.0, 0.20, 9.0),
        (0.42, 0.23, -142.0),
        (0.53, 0.18, -161.0),
        (0.63, 0.09, 139.0),
        (0.80, 0.37, 36.0),
        (0.955, 0.84, 7.0),
        (1.0, 1.0, 0.0),
    ],
    &[
        (0.0, 0.32, 9.0),
        (0.42, 0.44, -168.0),
        (0.53, 0.43, -172.0),
        (0.63, 0.27, 174.0),
        (0.80, 0.30, 50.0),
        (0.955, 0.81, 8.0),
        (1.0, 1.0, 0.0),
    ],
];

pub const BOTTLENOSE: Way = Way {
    rises: true,
    beats: &[
        vec2(0.0, 0.40),
        vec2(0.4, 0.95),
        vec2(1.0, 1.47),
        vec2(4.6, 4.51),
    ],
    strong: 9.0,
    swing: [0.20, 0.36],
    line: DOLPHIN_LINE,
    drag: 0.078,
    feather: 0.60,
    trails: false,
    down: [0.45, 0.90],
    curl: 0.30,
    glides: true,
    bank: 0.90,
    supple: 1.1,
    snap: 3.0,
    quick: 5.0,
    small: [0.0; 2],
    oars: None,
    loose: Some(Loose {
        beats: 0.59,
        swing: 0.375,
        line: DOLPHIN_EASE,
        arch: 0.36,
        again: 0.88,
    }),
    lies: 0.0,
    nose: 0.0,
    soft: None,
};

/// Orca: stiffer anterior body and more compact caudal drive than bottlenose.
const ORCA_LINE: [&[Mark]; 2] = [
    &[
        (0.0, 0.14, 12.0),
        (0.42, 0.15, -146.0),
        (0.55, 0.14, -168.0),
        (0.67, 0.11, 130.0),
        (0.82, 0.39, 34.0),
        (0.955, 0.85, 6.0),
        (1.0, 1.0, 0.0),
    ],
    &[
        (0.0, 0.22, 12.0),
        (0.42, 0.28, -164.0),
        (0.55, 0.30, -172.0),
        (0.67, 0.22, 165.0),
        (0.82, 0.35, 44.0),
        (0.955, 0.83, 7.0),
        (1.0, 1.0, 0.0),
    ],
];

/// Large whales (blue, humpback, sperm): stiff anterior keel, power loaded in
/// the posterior third.
const RORQUAL_LINE: [&[Mark]; 2] = [
    &[
        (0.0, 0.10, 10.0),
        (0.40, 0.09, -150.0),
        (0.56, 0.11, -170.0),
        (0.70, 0.15, 118.0),
        (0.84, 0.44, 30.0),
        (0.955, 0.86, 6.0),
        (1.0, 1.0, 0.0),
    ],
    &[
        (0.0, 0.16, 10.0),
        (0.40, 0.18, -164.0),
        (0.56, 0.22, -174.0),
        (0.70, 0.24, 152.0),
        (0.84, 0.46, 40.0),
        (0.955, 0.84, 7.0),
        (1.0, 1.0, 0.0),
    ],
];

pub const ORCA: Way = Way {
    // At 1.4 m/s it was tagged in the sea, the rest was filmed in pools.
    beats: &[
        vec2(0.0, 0.15),
        vec2(0.25, 0.43),
        vec2(0.7, 1.32),
        vec2(2.0, 2.12),
    ],
    strong: 5.0,
    swing: [0.20, 0.30],
    line: ORCA_LINE,
    feather: 0.62,
    bank: 0.80,
    supple: 0.9,
    snap: 2.2,
    // Kicks as often as it was tagged; that it kicks like a dolphin is a guess.
    loose: Some(Loose {
        beats: 0.43,
        swing: 0.285,
        line: DOLPHIN_EASE,
        arch: 0.28,
        again: 0.90,
    }),
    ..BOTTLENOSE
};

/// Beats by the line through nineteen of them, 1.5 to 3.8 m/s; it swings its
/// flukes less the faster it goes, 0.27 to 0.13 of its length, so a sprint's
/// swing is a guess. So is its kick at ease.
pub const BELUGA: Way = Way {
    beats: &[
        vec2(0.0, 0.18),
        vec2(0.2, 0.43),
        vec2(0.4, 0.72),
        vec2(1.1, 1.74),
    ],
    strong: 2.0,
    swing: [0.20, 0.27],
    feather: 0.62,
    bank: 0.55,
    supple: 1.2,
    snap: 2.2,
    loose: Some(Loose {
        beats: 0.36,
        swing: 0.27,
        line: DOLPHIN_EASE,
        arch: 0.26,
        again: 0.90,
    }),
    ..BOTTLENOSE
};

/// A Florida manatee, by Kojeszewski and Fish 2007 (J. Exp. Biol. 210, 2411):
/// 0.24 beats a second and 0.22 more for each metre a second, for one of 3.34
/// m; its tail tip goes 0.21 of its length at every speed (0.33 at most), its
/// snout 0.10, its eyes 0.04, its peduncle 0.10 and 100 degrees ahead of the
/// tip; one wave is 0.9 of its length. In haste it beats 0.8 times a second at
/// 5 m/s (Hartman 1979). How far the belly swings, and how it turns, is a guess.
const MANATEE_LINE: &[Mark] = &[
    (0.0, 0.48, 40.0),
    (0.08, 0.19, 8.0),
    (0.30, 0.24, -80.0),
    (0.55, 0.32, 180.0),
    (0.76, 0.48, 100.0),
    (0.90, 0.78, 40.0),
    (1.0, 1.0, 0.0),
];

pub const MANATEE: Way = Way {
    beats: &[vec2(0.0, 0.24), vec2(0.33, 0.48), vec2(1.55, 0.80)],
    strong: 1.4,
    swing: [0.21, 0.33],
    line: [MANATEE_LINE; 2],
    feather: 0.45,
    down: [0.30, 0.50],
    curl: 0.10,
    bank: 0.30,
    supple: 0.9,
    snap: 1.6,
    quick: 3.0,
    loose: None,
    ..BOTTLENOSE
};

/// Tagged at 1.6 m/s; faster than that its rates are a guess between the orca
/// and the blue whale.
pub const SPERM_WHALE: Way = Way {
    beats: &[
        vec2(0.0, 0.10),
        vec2(0.14, 0.20),
        vec2(0.25, 0.32),
        vec2(0.6, 0.70),
    ],
    strong: 0.9,
    swing: [0.20, 0.27],
    line: RORQUAL_LINE,
    loose: None,
    bank: 0.40,
    supple: 0.6,
    snap: 1.4,
    ..BOTTLENOSE
};

pub const BLUE_WHALE: Way = Way {
    beats: &[
        vec2(0.0, 0.10),
        vec2(0.098, 0.18),
        vec2(0.137, 0.24),
        vec2(0.35, 0.50),
    ],
    strong: 0.35,
    swing: [0.20, 0.26],
    line: RORQUAL_LINE,
    loose: None,
    bank: 0.35,
    supple: 0.5,
    snap: 1.2,
    ..BOTTLENOSE
};

/// Tagged on its tail at 2.6 m/s: 0.25 beats a second that swing 2.6 m. The
/// rates of a sprint are a guess.
pub const HUMPBACK: Way = Way {
    beats: &[
        vec2(0.0, 0.12),
        vec2(0.235, 0.25),
        vec2(0.35, 0.36),
        vec2(0.8, 0.75),
    ],
    strong: 0.8,
    swing: [0.235, 0.28],
    snap: 1.5,
    ..BLUE_WHALE
};

/// Rates by the length rule of the same paper.
pub const BLUE_WHALE_CALF: Way = Way {
    beats: &[
        vec2(0.0, 0.15),
        vec2(0.24, 0.30),
        vec2(0.35, 0.41),
        vec2(0.8, 0.80),
    ],
    strong: 0.8,
    snap: 1.5,
    ..BLUE_WHALE
};

/// Stiff in front, all in the tail. How long the wave is, is a guess.
pub const WHITE_SHARK: Way = Way {
    rises: false,
    beats: &[
        vec2(0.0, 0.28),
        vec2(0.27, 0.42),
        vec2(0.6, 0.85),
        vec2(1.86, 2.50),
        vec2(2.6, 3.0),
    ],
    strong: 1.6,
    swing: [0.19, 0.27],
    line: [
        &[
            (0.0, 0.20, 270.0),
            (0.22, 0.10, 215.0),
            (0.45, 0.12, 155.0),
            (0.65, 0.32, 100.0),
            (0.83, 0.63, 48.0),
            (1.0, 1.0, 0.0),
        ],
        &[
            (0.0, 0.32, 260.0),
            (0.22, 0.14, 210.0),
            (0.45, 0.24, 150.0),
            (0.65, 0.46, 96.0),
            (0.83, 0.72, 46.0),
            (1.0, 1.0, 0.0),
        ],
    ],
    drag: 0.10,
    feather: 0.55,
    down: [0.0; 2],
    curl: 0.0,
    glides: false,
    loose: None,
    bank: 0.55,
    supple: 1.0,
    snap: 2.2,
    ..BOTTLENOSE
};

/// The grey sharks of reefs and coasts, from the blacktip: the head swings
/// half as far as the tail.
pub const REEF_SHARK: Way = Way {
    beats: &[
        vec2(0.0, 0.35),
        vec2(0.36, 0.53),
        vec2(0.75, 0.82),
        vec2(3.0, 3.3),
    ],
    strong: 5.0,
    swing: [0.22, 0.32],
    line: [
        &[
            (0.0, 0.42, 330.0),
            (0.22, 0.16, 280.0),
            (0.45, 0.24, 190.0),
            (0.65, 0.42, 125.0),
            (0.83, 0.68, 60.0),
            (1.0, 1.0, 0.0),
        ],
        &[
            (0.0, 0.50, 330.0),
            (0.22, 0.22, 280.0),
            (0.45, 0.36, 190.0),
            (0.65, 0.55, 125.0),
            (0.83, 0.76, 60.0),
            (1.0, 1.0, 0.0),
        ],
    ],
    bank: 0.4,
    supple: 1.9,
    snap: 3.0,
    ..WHITE_SHARK
};

/// Whale shark: broader slow-cruise posterior sweep than reef sharks.
const WHALE_SHARK_LINE: [&[Mark]; 2] = [
    &[
        (0.0, 0.30, 355.0),
        (0.24, 0.14, 295.0),
        (0.48, 0.34, 205.0),
        (0.66, 0.52, 132.0),
        (0.84, 0.74, 62.0),
        (1.0, 1.0, 0.0),
    ],
    &[
        (0.0, 0.40, 355.0),
        (0.24, 0.20, 295.0),
        (0.48, 0.44, 205.0),
        (0.66, 0.62, 132.0),
        (0.84, 0.80, 62.0),
        (1.0, 1.0, 0.0),
    ],
];

/// Tagged as it cruised at the surface: a beat takes 6.6 to 7.8 seconds. How
/// it hurries is a guess; midline is broadened for wide slow cruising.
pub const WHALE_SHARK: Way = Way {
    beats: &[
        vec2(0.0, 0.09),
        vec2(0.14, 0.14),
        vec2(0.30, 0.26),
        vec2(0.8, 0.70),
    ],
    strong: 0.8,
    line: WHALE_SHARK_LINE,
    bank: 0.3,
    supple: 1.0,
    snap: 1.4,
    ..REEF_SHARK
};

/// More than one wave on its body at once.
pub const LEOPARD_SHARK: Way = Way {
    beats: &[
        vec2(0.0, 0.45),
        vec2(0.35, 0.62),
        vec2(1.0, 1.13),
        vec2(2.0, 2.05),
    ],
    strong: 4.0,
    swing: [0.20, 0.32],
    line: [
        &[
            (0.0, 0.26, 450.0),
            (0.30, 0.144, 315.0),
            (0.50, 0.28, 225.0),
            (0.70, 0.50, 135.0),
            (0.85, 0.74, 67.0),
            (1.0, 1.0, 0.0),
        ],
        &[
            (0.0, 0.40, 450.0),
            (0.30, 0.24, 315.0),
            (0.50, 0.42, 225.0),
            (0.70, 0.62, 135.0),
            (0.85, 0.80, 67.0),
            (1.0, 1.0, 0.0),
        ],
    ],
    bank: 0.2,
    supple: 2.4,
    snap: 3.2,
    ..WHITE_SHARK
};

/// The midline of most bony fishes: they swing least a quarter of the
/// way back, and more than one wave seldom lies on them.
pub const TROUT: Way = Way {
    beats: &[vec2(0.0, 0.0), vec2(12.0, 13.8)],
    small: [0.52, -0.59],
    strong: 14.0,
    swing: [0.15, 0.24],
    line: [
        &[
            (0.0, 0.24, 424.0),
            (0.23, 0.17, 326.0),
            (0.50, 0.28, 212.0),
            (0.70, 0.48, 127.0),
            (0.85, 0.72, 64.0),
            (1.0, 1.0, 0.0),
        ],
        &[
            (0.0, 0.34, 424.0),
            (0.23, 0.22, 326.0),
            (0.50, 0.38, 212.0),
            (0.70, 0.58, 127.0),
            (0.85, 0.79, 64.0),
            (1.0, 1.0, 0.0),
        ],
    ],
    drag: 0.10,
    feather: 0.60,
    trails: true,
    bank: 0.20,
    supple: 2.2,
    snap: 4.5,
    quick: 12.0,
    ..WHITE_SHARK
};

/// A grown salmon: a trout's way, seldom in a hurry.
pub const SALMON: Way = Way {
    swing: [0.16, 0.24],
    strong: 9.0,
    snap: 3.5,
    quick: 9.0,
    ..TROUT
};

/// Kicks and glides, in quick small beats. The gliding is a guess.
pub const SARDINE: Way = Way {
    beats: &[vec2(0.0, 0.0), vec2(15.0, 16.0)],
    swing: [0.18, 0.24],
    glides: true,
    strong: 18.0,
    snap: 5.0,
    quick: 15.0,
    supple: 1.9,
    ..TROUT
};

/// Jacks and dorado: a stiffer front, all from the middle back.
pub const JACK: Way = Way {
    beats: &[vec2(0.0, 0.0), vec2(12.0, 14.4)],
    swing: [0.18, 0.25],
    line: TUNA_LINE,
    supple: 1.6,
    snap: 3.5,
    quick: 10.0,
    ..TROUT
};

const TUNA_LINE: [&[Mark]; 2] = [
    &[
        (0.0, 0.21, 293.0),
        (0.25, 0.10, 220.0),
        (0.50, 0.17, 146.0),
        (0.70, 0.36, 88.0),
        (0.85, 0.65, 44.0),
        (1.0, 1.0, 0.0),
    ],
    &[
        (0.0, 0.24, 293.0),
        (0.25, 0.12, 220.0),
        (0.50, 0.22, 146.0),
        (0.70, 0.43, 88.0),
        (0.85, 0.70, 44.0),
        (1.0, 1.0, 0.0),
    ],
];

/// The body is a stiff spindle; the tail goes on its narrow root like a wing.
pub const TUNA: Way = Way {
    beats: &[vec2(0.0, 0.0), vec2(9.0, 9.5)],
    small: [0.68, -0.60],
    swing: [0.17, 0.22],
    drag: 0.055,
    feather: 0.62,
    strong: 10.0,
    bank: 0.45,
    supple: 0.9,
    snap: 2.2,
    quick: 7.0,
    ..JACK
};

/// Its stride is known (0.76 lengths) and its quickest beat (7.4 a second),
/// both from the sailfish. That it is as stiff as a tuna is a guess.
pub const MARLIN: Way = Way {
    beats: &[vec2(0.0, 0.0), vec2(5.5, 7.2)],
    small: [0.10, -0.50],
    swing: [0.19, 0.25],
    drag: 0.05,
    strong: 7.0,
    supple: 1.2,
    snap: 3.0,
    ..TUNA
};

/// More than one and a half waves, from the head on.
pub const EEL: Way = Way {
    beats: &[vec2(0.0, 0.0), vec2(3.0, 5.1)],
    small: [0.30, -0.59],
    swing: [0.139, 0.22],
    line: [
        &[
            (0.0, 0.08, 596.0),
            (0.30, 0.145, 417.0),
            (0.50, 0.25, 298.0),
            (0.70, 0.437, 179.0),
            (0.85, 0.66, 89.0),
            (1.0, 1.0, 0.0),
        ],
        &[
            (0.0, 0.20, 596.0),
            (0.30, 0.32, 417.0),
            (0.50, 0.45, 298.0),
            (0.70, 0.62, 179.0),
            (0.85, 0.80, 89.0),
            (1.0, 1.0, 0.0),
        ],
    ],
    feather: 0.73,
    strong: 5.0,
    bank: 0.0,
    supple: 3.4,
    snap: 2.5,
    quick: 8.0,
    ..TROUT
};

/// A grown axolotl, with a wave 0.60 of its length long. Its tail tip goes 0.097
/// lengths to either side, whatever the speed, and each beat takes it 0.36
/// lengths on (0.345 and 0.38 in two studies: D'Août and Aerts 1997 and 1999). It
/// swings least just behind the head; how much there, and at the snout, is a
/// guess, as are its strength and its turns.
pub const AXOLOTL: Way = Way {
    beats: &[vec2(0.0, 0.0), vec2(3.3, 9.2)],
    small: [0.0, 0.0],
    swing: [0.194, 0.200],
    line: [&AXOLOTL_LINE, &AXOLOTL_LINE],
    feather: 0.0,
    strong: 2.5,
    glides: false,
    bank: 0.0,
    // Its hips stand higher than its head; in the water its back is level.
    nose: 0.11,
    supple: 2.4,
    snap: 2.0,
    quick: 6.0,
    ..TROUT
};

const AXOLOTL_LINE: [Mark; 6] = [(0.0, 0.20, 600.0), (0.17, 0.11, 498.0), (0.40, 0.23, 360.0), (0.60, 0.43, 240.0), (0.80, 0.70, 120.0), (1.0, 1.0, 0.0)];

/// Rows about on its breast fins; its tail is for haste. Rates and the change
/// from fins to tail are the surfperch's.
pub const ROWER: Way = Way {
    beats: &[vec2(0.0, 0.0), vec2(12.0, 12.0)],
    swing: [0.18, 0.27],
    feather: 0.50,
    drag: 0.14,
    strong: 16.0,
    snap: 5.5,
    quick: 14.0,
    oars: Some(Oars {
        beats: [0.51, -0.36, 0.76],
        most: 1.75,
        wings: 0.25,
        reach: 0.55,
        turns: false,
        drifts: None,
    }),
    ..TROUT
};

/// Flies on its breast fins, as wrasses and parrotfish do.
pub const WRASSE: Way = Way {
    oars: Some(Oars {
        beats: [1.06, -0.36, 0.55],
        most: 3.5,
        wings: 1.0,
        reach: 0.95,
        turns: false,
        drifts: None,
    }),
    ..ROWER
};

/// Rows a little and swims a little: rockfish, bass, lingcod. When it changes
/// from one to the other is a guess.
pub const BASS: Way = Way {
    drag: 0.12,
    snap: 4.5,
    quick: 12.0,
    oars: Some(Oars {
        beats: [0.45, -0.36, 0.70],
        most: 0.75,
        wings: 0.15,
        reach: 0.45,
        turns: true,
        drifts: None,
    }),
    ..ROWER
};

/// A stiff ball that fans itself along; what it does with its tail is a guess.
pub const PUFFER: Way = Way {
    beats: &[vec2(0.0, 0.0), vec2(6.0, 7.0)],
    line: TUNA_LINE,
    drag: 0.30,
    strong: 5.0,
    supple: 0.9,
    snap: 3.0,
    oars: Some(Oars {
        beats: [1.30, -0.36, 0.90],
        most: 1.2,
        wings: 0.1,
        reach: 0.50,
        turns: true,
        drifts: None,
    }),
    ..ROWER
};

/// A tuna's, but limp: the back bends from the middle on. How far is a guess.
const ANGLERFISH_LINE: &[Mark] = &[
    (0.0, 0.26, 290.0),
    (0.25, 0.11, 220.0),
    (0.50, 0.25, 140.0),
    (0.70, 0.48, 86.0),
    (0.85, 0.73, 44.0),
    (1.0, 1.0, 0.0),
];

/// The humpback anglerfish, all mouth and hardly any muscle. One of its kind
/// was filmed rowing: its body rolled from side to side with the strokes, 0.95 s
/// each way. That gives the rate, and says that left and right take turns. It
/// goes 0.24 lengths a second, and rows 26 s and drifts 11 s by turns; both of
/// these are from another family, the dreamers. A male of a third family opened
/// its gills every 8 to 13 s, 9.6 in the mean. While they drift they curl their
/// tail, and one bent itself into an L; ours goes nearly as far. They widen
/// their mouth too: 0.82 is how wide it stands in a photograph. How far it
/// rolls, how far fins, tail and lure go, how far a breath opens the jaw, how
/// often it gapes and all of its haste are guesses.
pub const ANGLERFISH: Way = Way {
    swing: [0.22, 0.30],
    line: [ANGLERFISH_LINE; 2],
    drag: 0.30,
    strong: 3.0,
    supple: 1.5,
    snap: 2.0,
    quick: 5.0,
    oars: Some(Oars {
        beats: [0.18, -0.36, 0.75],
        most: 0.9,
        wings: 0.25,
        reach: 0.50,
        turns: true,
        drifts: Some(Drifts {
            spells: [25.7, 10.7],
            rolls: 0.10,
            tail: 1.0,
        }),
    }),
    soft: Some(Soft {
        breath: [8.0, 13.0],
        jaw: [0.08, 0.30, 0.82],
        curls: 1.25,
        lure: 0.16,
    }),
    ..PUFFER
};

/// A flatfish with its left side up. Beats, swing and wave are the plaice's:
/// 3.5 a second at 1.1 lengths a second and 4.7 at 2.5, for one of 22 cm; the
/// tail goes 0.115 of its length above the ground, one wave is 0.74 of its
/// length, up is as strong as down, and its nose points 4 degrees up. Its swing
/// falls all the way from tail to snout, and the front two fifths hardly move;
/// the numbers between are a guess, as are its sprint's swing, how it scales
/// with size (a trout's), and that it glides between kicks also on the level.
pub const HALIBUT: Way = Way {
    beats: &[vec2(0.0, 0.0), vec2(3.0, 2.76)],
    small: [1.01, -0.59],
    swing: [0.115, 0.20],
    line: [
        &[
            (0.0, 0.08, 486.0),
            (0.20, 0.10, 389.0),
            (0.40, 0.20, 292.0),
            (0.60, 0.42, 195.0),
            (0.80, 0.70, 97.0),
            (1.0, 1.0, 0.0),
        ],
        &[
            (0.0, 0.14, 486.0),
            (0.20, 0.17, 389.0),
            (0.40, 0.29, 292.0),
            (0.60, 0.50, 195.0),
            (0.80, 0.75, 97.0),
            (1.0, 1.0, 0.0),
        ],
    ],
    // The fin lies on the wave: that is 26 degrees steep at the tail.
    feather: 0.45,
    glides: true,
    strong: 8.0,
    bank: 0.45,
    // On edge it hardly bends.
    supple: 0.35,
    snap: 3.0,
    quick: 8.0,
    lies: FRAC_PI_2,
    nose: 0.07,
    ..TROUT
};

/// Its back and belly fins swing to one side together, and the rump that
/// carries them goes along; the body before them is a stiff disc. How far they
/// swing is a guess.
pub const SUNFISH: Way = Way {
    beats: &[
        vec2(0.0, 0.18),
        vec2(0.28, 0.31),
        vec2(0.65, 0.54),
        vec2(2.3, 2.0),
    ],
    small: [0.0; 2],
    swing: [0.26, 0.36],
    line: [
        &[
            (0.0, 0.07, 190.0),
            (0.40, 0.04, 160.0),
            (0.62, 0.16, 40.0),
            (0.80, 0.50, 14.0),
            (1.0, 1.0, 0.0),
        ],
        &[
            (0.0, 0.10, 190.0),
            (0.40, 0.06, 160.0),
            (0.62, 0.20, 40.0),
            (0.80, 0.54, 14.0),
            (1.0, 1.0, 0.0),
        ],
    ],
    drag: 0.14,
    feather: 0.45,
    strong: 1.5,
    bank: 0.5,
    supple: 0.6,
    snap: 1.5,
    quick: 5.0,
    ..TROUT
};

const MIN_LONG: f32 = 1e-4;
const DEFAULT_LONG: f32 = 1.0;

#[inline]
fn safe_long(long: f32) -> f32 {
    if long.is_finite() {
        long.max(MIN_LONG)
    } else {
        DEFAULT_LONG
    }
}

#[inline]
fn safe_dt(dt: f32) -> f32 {
    if dt.is_finite() && dt > 0.0 { dt } else { 0.0 }
}

#[inline]
fn safe_finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let span = b - a;
    if !span.is_finite() || span.abs() < 1e-6 || !x.is_finite() {
        return 0.0;
    }
    let t = ((x - a) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Way {
    fn extra(&self, long: f32) -> f32 {
        let long = safe_long(long);
        self.small[0] * long.powf(self.small[1])
    }

    /// Beats a second that hold a speed of `u` lengths a second, for one that
    /// is `long` metres.
    #[must_use]
    pub fn rate(&self, u: f32, long: f32) -> f32 {
        let u = safe_finite(u);
        let long = safe_long(long);
        let b = self.beats;
        let k = b
            .iter()
            .skip(1)
            .position(|p| u < p.x)
            .unwrap_or(b.len() - 2);
        let span = (b[k + 1].x - b[k].x).max(1e-6);
        let t = (u - b[k].x) / span;
        // No muscle beats much faster than it was ever seen to.
        (b[k].y + (b[k + 1].y - b[k].y) * t.max(0.0)).min(b[b.len() - 1].y) + self.extra(long)
    }

    /// The speed, in lengths a second, that this many beats a second hold.
    fn speed(&self, rate: f32, long: f32) -> f32 {
        let rate = safe_finite(rate);
        let long = safe_long(long);
        let b = self.beats;
        let rate = rate - self.extra(long);
        if rate <= b[0].y {
            // Slower than its slowest: it only sways.
            return 0.0;
        }
        let k = b
            .iter()
            .skip(1)
            .position(|p| rate < p.y)
            .unwrap_or(b.len() - 2);
        let span = (b[k + 1].y - b[k].y).max(1e-6);
        b[k].x + (b[k + 1].x - b[k].x) * (rate - b[k].y) / span
    }

    /// How hard it brakes when it is so much `over` the speed it wants. One
    /// that kicks and glides lets it run out, unless it has to stop there.
    fn stops(&self, want: f32, over: f32, long: f32) -> f32 {
        let much = smooth(0.0, 0.5 * want.max(0.12 * long), over);
        if self.glides {
            0.6 * much * smooth(0.40, 0.15, want / long)
        } else {
            much
        }
    }

    /// The swing of the midline at `x` as a turning arrow, against the tail
    /// tip's, when it works as hard as `hard`.
    /// `ease` is how much of it is a kick at its ease.
    fn mark(&self, x: f32, hard: f32, ease: f32) -> Vec2 {
        let one = |line: &[Mark]| {
            let arrow = |k: isize| {
                let (_, far, lead) = line[k.clamp(0, line.len() as isize - 1) as usize];
                Vec2::from_angle(lead.to_radians()) * far
            };
            let place = |k: isize| {
                let last = line.len() as isize - 1;
                line[k.clamp(0, last) as usize].0 + (k.min(0) + (k - last).max(0)) as f32 * 0.2
            };
            let k = line
                .iter()
                .skip(1)
                .position(|m| x < m.0)
                .unwrap_or(line.len() - 2) as isize;
            let (a, b) = (place(k), place(k + 1));
            let h = b - a;
            let t = ((x - a) / h).clamp(0.0, 1.0);
            let slope =
                |k: isize| (arrow(k + 1) - arrow(k - 1)) / (place(k + 1) - place(k - 1)) * h;
            let (t2, t3) = (t * t, t * t * t);
            arrow(k) * (2.0 * t3 - 3.0 * t2 + 1.0)
                + slope(k) * (t3 - 2.0 * t2 + t)
                + arrow(k + 1) * (3.0 * t2 - 2.0 * t3)
                + slope(k + 1) * (t3 - t2)
        };
        let line = one(self.line[0]).lerp(one(self.line[1]), hard);
        match self.loose {
            Some(l) if ease > 0.0 => line.lerp(one(l.line), ease),
            _ => line,
        }
    }
}

/// Where a swimming animal is in its beat, and all that its body does with it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Beat {
    /// Of one beat, 0 to 1: the tail goes up (or left) first.
    pub phase: f32,
    /// What is left of the last beat, in the same terms, while the first of a
    /// new spell begins: its phase and its swing.
    gone: [f32; 2],
    /// Beats a second.
    pub rate: f32,
    /// From end to end, in lengths.
    pub swing: f32,
    /// How hard it works, 0 at ease and 1 at its hardest.
    pub hard: f32,
    /// How far its breast fins are laid back by that.
    laid: f32,
    /// How far its breast fins are spread to stop it, 0 to 1.
    pub brake: f32,
    /// How far they are asked to be, which they come up to softly.
    stops: f32,
    /// Its roll, how it curves into its turn, and up or down.
    pub roll: f32,
    turn: f32,
    dive: f32,
    /// Where that is going.
    dives: f32,
    /// The arch it is on its way to while it flies.
    round: f32,
    /// Between two spells of kicks.
    rests: bool,
    /// Where its breast fins are in their stroke, how many strokes a second,
    /// and how far they go, 0 to 1.
    pub stroke: f32,
    strokes: f32,
    pub rows: f32,
    /// Seconds left of its spell of rowing, or, below nothing, of drifting.
    spell: f32,
    /// How much of what it does is a kick at its ease, 0 to 1.
    pub ease: f32,
    /// How far it is bent towards its belly by that, and the beats that are
    /// left of this spell and how full they are.
    slack: f32,
    arch: f32,
    left: f32,
    full: f32,
    /// What it plays, besides swimming: how far it has turned about its own
    /// length, how far its front end nods up, and how still it hangs.
    pub spin: f32,
    pub nod: f32,
    pub hang: f32,
    flesh: Slack,
}

/// Lengths the tail goes for each length ahead if it kicked on and on: a guess,
/// from a glide of three seconds that one kick has to pay for.
const PAYS: f32 = 0.15;

impl Beat {
    /// At rest, at some place of its beat, so that no two of a kind do the same.
    #[must_use]
    pub fn new(phase: f32) -> Self {
        let phase = if phase.is_finite() {
            phase.rem_euclid(1.0)
        } else {
            0.0
        };
        Self {
            phase,
            stroke: (phase * 3.7).rem_euclid(1.0),
            ..Self::default()
        }
    }

    /// On by `dt` seconds, `long` metres long, at `speed` and wanting `want`
    /// metres a second. Gives its speed afterwards.
    pub fn step(
        &mut self,
        way: &Way,
        long: f32,
        dt: f32,
        speed: f32,
        want: f32,
        hurry: bool,
    ) -> f32 {
        let speed = safe_finite(speed).max(0.0);
        let dt = safe_dt(dt);
        if dt == 0.0 {
            return speed;
        }
        let long = safe_long(long);
        let want = safe_finite(want).max(0.0);
        self.fades(dt);
        if let Some(soft) = &way.soft {
            self.lives(way, soft, dt, hurry);
        }
        self.round += (self.arch - self.round) * (1.0 - (-14.0 * dt).exp());
        let drag = way.drag / long;
        // Faster than that it beats on and on, as in the open sea.
        let at_ease = way.loose.filter(|_| !hurry && want < 1.15 * long);
        let to = if at_ease.is_some() { 1.0 } else { 0.0 };
        self.ease += (to - self.ease) * (1.0 - (-3.0 * dt).exp());
        if let Some(loose) = at_ease {
            return self.loosely(way, &loose, long, dt, speed, want);
        }
        self.arch *= (-3.0 * dt).exp();
        self.left = 0.0;
        // Kick and glide.
        let mut aim = want;
        if way.glides && !hurry {
            if self.rests && speed < 0.90 * want {
                self.rests = false;
            } else if !self.rests && speed > 1.08 * want {
                self.rests = true;
            }
            aim = 1.14 * want;
        } else {
            self.rests = false;
        }
        let over = speed - 1.15 * want;
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        self.stops += (way.stops(want, over, long) - self.stops) * soft(10.0);
        self.brake += (self.stops - self.brake) * soft(10.0);

        // How fast would the water have to be left behind to gain what is
        // missing? Half of it is done by beating faster, half by swinging
        // further, as far as each will go.
        let keen = if hurry { 0.52 * way.quick } else { 0.7 };
        let gain = ((aim - speed) * keen).min(way.strong);
        let still = self.rests || over > 0.0 || want < 0.02 * long;
        let pull = (speed * speed + gain.max(-0.5 * drag * speed * speed) / drag)
            .max(0.0)
            .sqrt();
        let most = way.swing[1] / way.swing[0];
        let far = if hurry {
            most
        } else {
            1.0 + 0.45 * (most - 1.0)
        };
        let between = (0.5 * (speed + pull)).max(0.05 * long);
        let mut wide = (pull / between).clamp(0.55, far);
        let mut rate = way.rate(pull / wide / long, long);
        if !hurry {
            // In its own time it does not strain.
            rate = rate.min(1.7 * way.rate(aim / long, long));
        }
        let mut rowed = 0.0;
        if let Some(oars) = way.oars {
            // Below its change of gait the fins do it all and the tail is
            // held still; above it, or in haste, they are laid on.
            let tail = hurry || aim > oars.most * long;
            let calm = !hurry && speed < 1.25 * oars.most * long;
            let go = if tail {
                0.0
            } else {
                (pull / long).min(1.2 * oars.most)
            };
            let strokes = oars.beats[0] * long.powf(oars.beats[1]) + oars.beats[2] * go;
            // Rows for a while, drifts for a while, never as long as before.
            let idles = oars.drifts.is_some_and(|d| self.drifts(&d, dt, speed));
            // Standing still it only fans.
            let far = if !calm || idles {
                0.0
            } else if over > 0.0 || want < 0.02 * long {
                0.45
            } else {
                1.0
            };
            self.strokes += (strokes - self.strokes) * soft(2.0 * strokes);
            self.rows += (far - self.rows) * soft(if hurry { 14.0 } else { 3.0 });
            self.stroke = (self.stroke + self.strokes * dt).fract();
            if !tail && far == 1.0 {
                let u = (self.strokes - oars.beats[0] * long.powf(oars.beats[1]))
                    / oars.beats[2].max(1e-6);
                // Wings push both ways, oars only on their way back.
                let beat = 1.0 + (0.9 - 0.5 * oars.wings) * (self.stroke * TAU).cos();
                rowed = (u.max(0.0) * long).powi(2) * self.rows * beat;
            }
            if !tail {
                wide = 0.0;
                if let Some(d) = oars.drifts.filter(|_| calm) {
                    // The tail goes with the fins, one sweep to a stroke.
                    (wide, rate) = (d.tail * self.rows, self.strokes);
                }
            }
        }
        if still {
            (wide, rate) = (0.0, self.rate);
        }
        let swing = wide * way.swing[0];
        if swing > 0.0 && self.swing < 0.015 {
            // From rest it draws its tail up first, then throws it down.
            let left = !way.rises && self.phase >= 0.5;
            self.begins(if left { 0.5 } else { 0.0 });
        }
        self.rate += (rate - self.rate) * soft(3.0 * rate.max(0.3));
        // The swing is taken up, and let go, within a beat.
        self.swing += (swing - self.swing) * soft(2.6 * self.rate.max(0.2));
        let hard = ((self.swing / way.swing[0] - 1.0) / (most - 1.0)).clamp(0.0, 1.0);
        self.hard += (hard - self.hard) * soft((4.0 * way.quick).min(24.0));
        self.laid += (self.hard - self.laid) * soft(8.0);
        self.phase = (self.phase + self.rate * dt).fract();

        let c = (self.phase * TAU).cos();
        let down = way.down[0] + (way.down[1] - way.down[0]) * self.hard;
        let held = way.speed(self.rate, long) * long * self.swing / way.swing[0];
        let push = held * held * 2.0 * c * c * (1.0 - down * c) + rowed;
        let slow = speed * speed + self.brake * (9.0 * speed * speed + 14.0 * long * speed);
        (speed + drag * (push - slow) * dt).max(0.0)
    }

    /// A soft body breathes, gapes, curls its tail, and its flesh follows late.
    fn lives(&mut self, way: &Way, soft: &Soft, dt: f32, hurry: bool) {
        let ease = |rate: f32| 1.0 - (-rate * dt).exp();
        let luck = |k: f32| ((self.stroke * 7.31 + self.phase * 3.7 + k) * 5.17).fract();
        let rolls = self.roll + self.rocks(way);
        let drifting = self.spell < 0.0 && !hurry;
        let f = &mut self.flesh;
        if f.takes == 0.0 {
            (f.breath, f.takes) = (luck(0.3), 0.5 * (soft.breath[0] + soft.breath[1]));
            f.waits = 6.0 + 20.0 * luck(0.7);
            f.time = 100.0 * luck(0.1);
            f.hangs = rolls;
        }
        f.time += dt;
        // Twice as fast when it works.
        f.breath += dt / f.takes * (1.0 + self.hard);
        if f.breath >= 1.0 {
            f.breath -= 1.0;
            // Most are short: the mean of them is a third of the way up.
            f.takes = soft.breath[0] + (soft.breath[1] - soft.breath[0]) * luck(f.time).powi(2);
        }
        // It gapes now and then, and when something startles it.
        f.waits -= dt;
        if f.waits < 0.0 || (hurry && !f.was) {
            f.gapes = 1.6 + luck(f.time);
            f.waits = 25.0 + 30.0 * luck(f.time + 0.4);
        }
        f.was = hurry;
        f.gapes = (f.gapes - dt).max(0.0);
        let wide = f32::from(f.gapes > 0.0);
        let keen = ease(if hurry { 7.0 } else { 3.0 });
        f.wide[0] += (wide - f.wide[0]) * keen;
        f.wide[1] += (f.wide[0] - f.wide[1]) * keen;
        // Each drift has a curl of its own; it lies straight again to row.
        if !drifting {
            f.curl[0] = 0.0;
        } else if f.curl[0] == 0.0 {
            let far = 0.45 + 0.55 * luck(0.9);
            let side = if luck(0.2) < 0.5 { -1.0 } else { 1.0 };
            f.curl[0] = side * far * soft.curls;
        }
        let keen = ease(if hurry {
            4.5
        } else if drifting {
            1.1
        } else {
            1.8
        });
        f.curl[1] += (f.curl[0] - f.curl[1]) * keen;
        f.curl[2] += (f.curl[1] - f.curl[2]) * keen;
        // Loose flesh swings after the body, one and a half times a second.
        let own = TAU * 1.5;
        f.swings += ((rolls - f.hangs) * own * own - 0.7 * own * f.swings) * dt;
        f.hangs += f.swings * dt;
    }

    /// Its soft parts, if it has any.
    #[must_use]
    pub fn flesh(&self, way: &Way) -> Option<Flesh> {
        let soft = way.soft?;
        let f = &self.flesh;
        let hill = |a: f32, b: f32, c: f32, d: f32| {
            smooth(a, b, f.breath) * (1.0 - smooth(c, d, f.breath))
        };
        // In through the mouth, which then shuts, and out past the gills.
        let [shut, opens, gapes] = soft.jaw;
        let jaw = shut + (opens - shut) * hill(0.0, 0.32, 0.36, 0.62);
        let sags = f.hangs - self.roll - self.rocks(way);
        // The tail fin bends against the water that it sweeps through.
        let sweep: f32 = self
            .both()
            .map(|[phase, swing]| swing / way.swing[0] * (phase * TAU - 0.5).cos())
            .iter()
            .sum();
        // The lure drifts about, and is wagged for a moment now and then.
        let t = f.time;
        let wags = smooth(0.80, 0.95, (t * 0.47).sin()) * (t * 9.4).sin();
        let sway = vec2((t * 0.61).sin() + 0.5 * (t * 1.13).sin(), (t * 0.43).sin());
        let root = soft.lure * vec2(0.45 * sway.x + 0.9 * wags, 0.6 * sway.y)
            + vec2(-0.5 * self.laid, -0.8 * sags);
        let late = smooth(0.80, 0.95, (t * 0.47).sin()) * (t * 9.4 - 1.1).sin();
        let tip =
            soft.lure * vec2(1.3 * late, 0.7 * (t * 0.43 - 0.6).sin()) + vec2(0.0, -1.5 * sags);
        Some(Flesh {
            jaw: jaw + (gapes - jaw) * f.wide[1],
            gills: hill(0.28, 0.55, 0.60, 0.95).max(0.5 * f.wide[1]),
            throat: hill(0.02, 0.36, 0.46, 0.92).max(f.wide[1]),
            sags,
            back_fin: -2.0 * sags - 0.20 * sweep,
            tail_fin: -0.42 * sweep,
            lure: [root, tip],
        })
    }

    /// How the outer half of the left (`side` 1) or right breast fin of a soft
    /// body turns on its inner half: it comes a little later in every stroke.
    #[must_use]
    pub fn tip_of_breast(&self, way: &Way, side: f32) -> Quat {
        let late = Self {
            stroke: self.stroke - 0.12,
            ..*self
        };
        (self.fin_of_breast(way, side).inverse() * late.fin_of_breast(way, side)).normalize()
    }

    /// Whether it drifts now, one that rows and drifts by turns.
    fn drifts(&mut self, way: &Drifts, dt: f32, speed: f32) -> bool {
        let was = self.spell;
        self.spell -= dt * was.signum();
        if was == 0.0 || was * self.spell <= 0.0 {
            // Its place in the stroke tells how long the next one is.
            let luck = 0.4 + 1.2 * (self.stroke * 7.31 + self.phase * 3.7 + speed * 41.0).fract();
            self.spell = if was > 0.0 {
                -way.spells[1] * luck
            } else {
                way.spells[0] * luck
            };
        }
        self.spell < 0.0
    }

    /// How far its strokes roll it.
    fn rocks(&self, way: &Way) -> f32 {
        let far = way.oars.and_then(|o| o.drifts).map_or(0.0, |d| d.rolls);
        far * self.rows * (self.stroke * TAU).sin()
    }

    /// The first beat of a spell, from `phase` on. What the last one left of
    /// itself dies away beside it: nothing on the body jumps.
    fn begins(&mut self, phase: f32) {
        if self.gone[1] < 1e-4 {
            self.gone = [self.phase, self.swing];
            (self.phase, self.swing) = (phase, 0.0);
        }
    }

    fn fades(&mut self, dt: f32) {
        self.gone[0] = (self.gone[0] + self.rate * dt).fract();
        self.gone[1] *= (-5.0 * dt).exp();
    }

    /// The beat there is, and what is left of the one before it.
    fn both(&self) -> [[f32; 2]; 2] {
        [[self.phase, self.swing], self.gone]
    }

    /// The same for one in its own time that kicks, and then lets it run.
    fn loosely(
        &mut self,
        way: &Way,
        loose: &Loose,
        long: f32,
        dt: f32,
        speed: f32,
        want: f32,
    ) -> f32 {
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        let over = speed - 1.25 * want;
        self.stops += (way.stops(want, over, long) - self.stops) * soft(10.0);
        self.brake += (self.stops - self.brake) * soft(10.0);
        // No two kicks are alike. Where the last one stopped tells the next.
        let luck = |k: f32| {
            ((speed * 7.31 + self.rate * 3.17 + self.roll * 5.3) * k)
                .fract()
                .abs()
        };
        let rests = self.left <= 0.0;
        if rests && want > 0.05 * long && speed < loose.again * want {
            self.left = if luck(13.7) < 0.35 { 2.0 } else { 1.0 };
            self.full = 0.86 + 0.24 * luck(29.3);
            if self.swing < 0.004 {
                // It draws its tail up first, then throws it down.
                self.begins(0.0);
            }
        }
        let kicks = self.left > 0.0;
        // The faster it wants to go, the quicker the kick.
        let pace = (want / (0.65 * long)).clamp(0.35, 2.2);
        let beats = loose.beats * pace.powf(0.6);
        let swing = if kicks {
            loose.swing * self.full * pace.clamp(0.6, 1.1)
        } else {
            0.0
        };
        // Hanging still it only sculls.
        let sculls = 0.07 * self.hang;
        self.rate += (beats - self.rate) * soft(3.0);
        self.swing +=
            (swing.max(sculls) - self.swing) * soft(7.0 * self.rate.clamp(0.2, 1.6 * beats));
        self.hard *= 1.0 - soft(3.0);
        self.laid += (self.hard - self.laid) * soft(8.0);
        // Its tail hangs slack for a while after a kick, then it levels out.
        self.slack = if kicks { 0.0 } else { self.slack + dt * beats };
        let bent = loose.arch
            * if kicks {
                1.0
            } else {
                1.9 * smooth(0.95, 0.70, self.slack)
            };
        let keen = if kicks {
            4.0 * self.rate.min(1.6 * beats)
        } else {
            1.6
        };
        self.arch += (bent - self.arch) * soft(keen);
        self.phase += self.rate * dt;
        if self.phase >= 1.0 {
            self.left -= 1.0;
            self.phase = self.phase.fract();
        }
        let c = (self.phase * TAU).cos();
        let held = self.rate * self.swing * long / PAYS * (1.0 - self.hang);
        let push = held * held * 2.0 * c * c * (1.0 - way.down[0] * c);
        let slow = speed * speed + self.brake * (9.0 * speed * speed + 14.0 * long * speed);
        (speed + way.drag / long * (push - slow) * dt).max(0.0)
    }

    /// Bends with a turn of `yaw` and a climb of `tilt` radians a second.
    pub fn bend(&mut self, way: &Way, long: f32, dt: f32, speed: f32, yaw: f32, tilt: f32) {
        let dt = safe_dt(dt);
        if dt == 0.0 {
            return;
        }
        let long = safe_long(long);
        let speed = safe_finite(speed).max(0.0);
        let yaw = safe_finite(yaw);
        let tilt = safe_finite(tilt);
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        // A body follows itself round the bend.
        let round = 0.65 * long / speed.max(0.35 * long);
        let bent = |w: f32, most: f32| most * (w * round / most).tanh();
        self.turn += (bent(yaw, way.supple) - self.turn) * soft(way.quick + 2.0);
        // One that lies on its side climbs with the bend it swims with.
        let flex = if way.lies == 0.0 {
            0.6 * way.supple
        } else {
            1.2
        };
        // Its back takes it up softly, however suddenly it changes its mind.
        self.dives += (bent(tilt, flex) - self.dives) * soft(9.0);
        self.dive += (self.dives - self.dive) * soft(9.0);
        let lean = -way.bank * (yaw * speed / (0.30 * 9.81)).tanh();
        self.roll += (lean - self.roll) * soft(3.0);
    }

    /// How far the midline at `x` lengths from the snout is up (or left), in
    /// lengths.
    #[must_use]
    pub fn off(&self, way: &Way, x: f32) -> f32 {
        let m = way.mark(x, self.hard, self.ease);
        self.both()
            .map(|[phase, swing]| 0.5 * swing * m.length() * (phase * TAU + m.to_angle()).sin())
            .iter()
            .sum()
    }

    /// Out of the water, after `step`: it lies along its own path, round over
    /// the top, and goes in snout first with the flukes following through one
    /// hole. `tilt` is how far its way points up, in radians.
    pub fn flies(&mut self, long: f32, dt: f32, speed: f32, tilt: f32) {
        let dt = safe_dt(dt);
        if dt == 0.0 {
            return;
        }
        let long = safe_long(long);
        let speed = safe_finite(speed).max(0.0);
        let tilt = safe_finite(tilt);
        let fast = speed.max(1.5);
        let round = (9.81 * long * tilt.cos() / (fast * fast)).min(0.95);
        // the tail follows; it is not thrown
        let soft = 1.0 - (-14.0 * dt).exp();
        self.round += (round - self.round) * soft;
        self.arch += (self.round - self.arch) * soft;
    }

    /// How the tail fin points: with the water that comes at it, but not all
    /// the way, so that it pushes. `root` is where it starts, in lengths.
    fn fin(&self, way: &Way, long: f32, speed: f32, root: f32) -> f32 {
        let mid = if way.trails {
            way.mark(0.5 * (root + 1.0), self.hard, self.ease)
        } else {
            Vec2::X
        };
        let down = way.down[0] + (way.down[1] - way.down[0]) * self.hard;
        // As it was filmed, it pitches in a plain sine; between beats it lies
        // still in line with the body. Soft angle-of-attack stall clamp keeps
        // high-slip strokes from over-feathering, plus gentle distal fluke
        // camber bias on asymmetric downstrokes.
        let one = |[phase, swing]: [f32; 2]| {
            let rise = PI * self.rate * swing * long * mid.length();
            let raw_aoa = rise.atan2(speed.max(0.25 * long));
            let aoa = 1.05 * (raw_aoa / 1.05).tanh();
            let theta = phase * TAU + mid.to_angle();
            let camber = -0.04
                * down
                * (1.0 - self.ease)
                * (swing / way.swing[0]).min(1.5)
                * theta.sin().max(0.0);
            (way.feather * aoa * theta.cos() + camber) * smooth(0.0, 0.16, swing)
        };
        let feathers: f32 = self.both().map(one).iter().sum();
        // In a kick at its ease the film shows the way of the tail itself: it
        // is thrown on in line with the peduncle, up as well as down.
        let thrown = (self.off(way, root) - self.off(way, 1.0)).atan2(1.0 - root);
        if way.feather == 0.0 { thrown } else { feathers.lerp(thrown, self.ease) }
    }

    /// Lays the joints of a spine on the midline.
    ///
    /// `joints` are the places of the spine's joints back from the snout, in
    /// lengths; the trunk is all before the second, the tail fin all behind
    /// the last. `rest` is where they start at rest, `frame` how the animal
    /// as a whole points (+z ahead, +y up) and `at` where its first joint
    /// would be if it did not swing.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn spine(
        &self,
        way: &Way,
        long: f32,
        speed: f32,
        joints: &[f32],
        rest: &[Vec3],
        frame: Quat,
        at: Vec3,
    ) -> Vec<(Quat, Vec3)> {
        let n = joints.len();
        let lean = self.roll + self.spin + self.rocks(way);
        let roll = lean + way.lies;
        let whole = frame * Quat::from_rotation_x(-way.nose) * Quat::from_rotation_z(roll);
        // Angle of each piece above (or left of) the way it goes.
        let mut lines: Vec<f32> = (0..n)
            .map(|k| {
                if k + 1 == n {
                    return self.fin(way, long, speed, joints[k]);
                }
                let (a, b) = (if k == 0 { 0.0 } else { joints[k] }, joints[k + 1]);
                (self.off(way, a) - self.off(way, b)).atan2(b - a)
            })
            .collect();
        // Curled towards the belly: head and tail down.
        let curl = way.curl * self.hard * (1.0 - self.ease);
        // Gentle heave and pitch vortex recoil from asymmetric fluke downstroke.
        let active = if way.rises { 1.0 - self.ease } else { 0.0 };
        let down = way.down[0] + (way.down[1] - way.down[0]) * self.hard;
        let drive = (self.phase * TAU).cos();
        let amp = (self.swing / way.swing[0]).min(1.8);
        let recoil_pitch = 0.025 * down * active * amp * drive;
        let recoil_heave = 0.008 * down * active * self.swing * (-drive).max(0.0);
        for (k, line) in lines.iter_mut().enumerate() {
            let back = (k as f32 + 0.5) / n as f32;
            // The arch is all behind the chest, which keeps its line.
            *line += curl * (back - 0.45) + self.arch * back;
            // A nod is in its front end, and gone at the tail.
            *line += (self.nod + recoil_pitch) * (1.0 - k as f32 / (n - 1) as f32).powi(2);
        }
        let beat = |a: f32| {
            if way.rises {
                Quat::from_rotation_x(-a)
            } else {
                Quat::from_rotation_y(a)
            }
        };
        let up = if way.rises { Vec3::Y } else { Vec3::X };
        // The turn is about the world's upright, wherever its back is now.
        let axis = Quat::from_rotation_z(-roll) * Vec3::Y;
        let across = Quat::from_rotation_z(-way.lies) * Vec3::X;
        // A tail that curls turns the rest of it a little the other way.
        let curled = self.flesh.curl[2];
        let against = Quat::from_rotation_y(-0.18 * curled);
        let trunk = (whole * beat(lines[0]) * against).normalize();
        let start = at
            + whole
                * up
                * (self
                    .off(way, 0.0)
                    .lerp(self.off(way, joints[1]), joints[0] / joints[1])
                    + recoil_heave)
                * long;
        let mut out = vec![(trunk, start)];
        // The middle of the back bends most, the peduncle less, the fin least.
        let share = |k: usize| 1.0 + (PI * k as f32 / n as f32).sin();
        let all: f32 = (1..n).map(share).sum();
        // It curls most in the root of its tail, and a little before that.
        let curls = |k: usize| (k as f32 - 0.6) * (n as f32 - 0.5 - k as f32);
        let whole_curl: f32 = (1..n).map(curls).sum();
        for k in 1..n {
            let (turned, from) = out[k - 1];
            let s = share(k) / all;
            let round = Quat::from_axis_angle(axis, -self.turn * s)
                * Quat::from_axis_angle(across, self.dive * s);
            let curl = Quat::from_rotation_y(curled * curls(k) / whole_curl);
            let turn = beat(lines[k] - lines[k - 1]) * round * curl;
            out.push((
                (turned * turn).normalize(),
                from + turned * (rest[k] - rest[k - 1]),
            ));
        }
        out
    }

    /// A rowing fin: broad side back when it pushes, on edge when it returns;
    /// laid on the body when it is not needed.
    fn oar(&self, oars: &Oars, side: f32, inner: f32) -> Quat {
        let late = if oars.turns && side < 0.0 { PI } else { 0.0 };
        let a = self.stroke * TAU + late;
        let r = oars.reach * self.rows;
        // One that drifts holds them out, and lays them back only in haste.
        let shut = if oars.drifts.is_some() {
            self.laid
        } else {
            1.0 - self.rows
        };
        let laid = 0.80 * shut * (1.0 - self.brake);
        // The stroke pushes hardest in its middle, where the fin is quickest.
        let back =
            laid - 0.30 * self.rows - 0.25 * self.brake + r * (1.0 - 0.75 * oars.wings) * a.sin();
        let lift = r * (0.35 + 0.65 * oars.wings) * a.cos();
        let edge = r * (0.75 * a.cos() - 0.95 * oars.wings * a.sin()) * 0.8;
        Quat::from_rotation_y(side * back)
            * Quat::from_rotation_z(side * (lift - 0.10 * self.brake - inner))
            * Quat::from_rotation_x(edge - 0.75 * self.brake)
    }

    /// How the left (`side` 1) or right (-1) breast fin turns on the trunk.
    #[must_use]
    pub fn fin_of_breast(&self, way: &Way, side: f32) -> Quat {
        // Laid back in a sprint, spread and tipped up to stop. A dolphin's
        // work against its flukes, a quarter of a beat behind, and so keep
        // its head steady.
        let back = 0.45 * self.laid * (1.0 - self.ease) * (1.0 - self.brake) - 0.25 * self.brake;
        let is_shark = !way.rises && !way.trails && way.oars.is_none() && way.lies == 0.0;
        let trim = if way.rises {
            self.both()
                .map(|[phase, swing]| 1.1 * swing * (phase * TAU - 0.5 * PI).sin())
                .iter()
                .sum()
        } else if is_shark {
            // Mild steady positive (leading-edge up) pitch trim offset to
            // counter heterocercal caudal down-torque.
            -0.07 * (1.0 - self.brake)
        } else {
            0.0
        };
        // Differential left/right aileron pitch during turning: outside fin
        // pitches leading-edge up for lift, inside pitches down.
        let turn_ratio = self.turn / way.supple;
        let aileron = -0.14 * turn_ratio * side;
        // The one inside the turn goes down.
        let inner = 0.22 * turn_ratio * side;
        if let Some(oars) = way.oars {
            return self.oar(&oars, side, inner);
        }
        Quat::from_rotation_y(side * back)
            * Quat::from_rotation_z(-side * (0.10 * self.brake + inner))
            * Quat::from_rotation_x(trim + aileron - 0.75 * self.brake)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod kintsugi_tests {
    use super::*;

    #[test]
    fn shark_heterocercal_trim_and_differential_ailerons() {
        let rest = Beat::default();
        // Shark gets mild positive (leading-edge up) trim offset; bony fish does not.
        let shark_l = rest.fin_of_breast(&WHITE_SHARK, 1.0);
        let trout_l = rest.fin_of_breast(&TROUT, 1.0);
        let shark_pitch = (shark_l * Vec3::Z).y;
        let trout_pitch = (trout_l * Vec3::Z).y;
        assert!(shark_pitch > 0.04, "shark trim pitch {shark_pitch}");
        assert!(trout_pitch.abs() < 1e-4, "trout trim pitch {trout_pitch}");

        // Differential left/right aileron pitch during a right turn (turn > 0).
        let turning = Beat {
            turn: 0.6 * BOTTLENOSE.supple,
            ..Beat::default()
        };
        let left = turning.fin_of_breast(&BOTTLENOSE, 1.0) * Vec3::Z;
        let right = turning.fin_of_breast(&BOTTLENOSE, -1.0) * Vec3::Z;
        assert!(left.y > 0.0 && right.y < 0.0, "left {left:?} right {right:?}");
    }

    #[test]
    fn species_midlines_are_biologically_differentiated() {
        // Large whales and orcas have stiffer anterior keels than bottlenose.
        let b_mid = BOTTLENOSE.mark(0.42, 0.0, 0.0).length();
        let o_mid = ORCA.mark(0.42, 0.0, 0.0).length();
        let w_mid = BLUE_WHALE.mark(0.42, 0.0, 0.0).length();
        assert!(o_mid < b_mid && w_mid < b_mid, "b={b_mid} o={o_mid} w={w_mid}");
        // Whale shark cruises with a broader midbody sweep than reef shark.
        let r_mid = REEF_SHARK.mark(0.48, 0.0, 0.0).length();
        let ws_mid = WHALE_SHARK.mark(0.48, 0.0, 0.0).length();
        assert!(ws_mid > r_mid, "reef={r_mid} whale_shark={ws_mid}");
    }

    #[test]
    fn asymmetric_fluke_downstroke_produces_heave_recoil() {
        let spine = [0.30, 0.42, 0.53, 0.63, 0.73, 0.82, 0.90, 0.955];
        let long = 2.6;
        let rest: Vec<Vec3> = spine.iter().map(|x| Vec3::Z * (0.30 - x) * long).collect();
        let b_down = Beat {
            phase: 0.5, // cos = -1 (peak downstroke recoil)
            rate: 1.5,
            swing: 0.24,
            hard: 0.4,
            ..Beat::default()
        };
        let b_sym = Beat {
            ..b_down
        };
        let sym_way = Way {
            down: [0.0, 0.0],
            ..BOTTLENOSE
        };
        let j_asym = b_down.spine(&BOTTLENOSE, long, 3.0, &spine, &rest, Quat::IDENTITY, Vec3::ZERO);
        let j_sym = b_sym.spine(&sym_way, long, 3.0, &spine, &rest, Quat::IDENTITY, Vec3::ZERO);
        assert!(j_asym[0].1.y > j_sym[0].1.y, "asym={} sym={}", j_asym[0].1.y, j_sym[0].1.y);
    }

    #[test]
    fn guards_degenerate_dt_and_scale_across_all_water_ways() {
        let all = [
            ("BOTTLENOSE", &BOTTLENOSE), ("ORCA", &ORCA), ("BELUGA", &BELUGA),
            ("MANATEE", &MANATEE), ("SPERM_WHALE", &SPERM_WHALE), ("BLUE_WHALE", &BLUE_WHALE),
            ("HUMPBACK", &HUMPBACK), ("BLUE_WHALE_CALF", &BLUE_WHALE_CALF), ("WHITE_SHARK", &WHITE_SHARK),
            ("REEF_SHARK", &REEF_SHARK), ("WHALE_SHARK", &WHALE_SHARK), ("LEOPARD_SHARK", &LEOPARD_SHARK),
            ("TROUT", &TROUT), ("SALMON", &SALMON), ("SARDINE", &SARDINE),
            ("JACK", &JACK), ("TUNA", &TUNA), ("MARLIN", &MARLIN),
            ("EEL", &EEL), ("ROWER", &ROWER), ("WRASSE", &WRASSE),
            ("BASS", &BASS), ("PUFFER", &PUFFER), ("ANGLERFISH", &ANGLERFISH),
            ("HALIBUT", &HALIBUT), ("SUNFISH", &SUNFISH),
        ];
        for (name, way) in all {
            for scale in [0.0, -1.0, f32::NAN, 1e-8, 1.0] {
                for dt in [0.0, -1.0, f32::NAN, f32::INFINITY, 0.25] {
                    let mut beat = Beat::new(f32::NAN);
                    let mut speed = 0.4 * scale;
                    for _ in 0..3 {
                        let next = beat.step(way, scale, dt, speed, 0.8 * scale, false);
                        assert!(next.is_finite() && next >= 0.0, "way={name} scale={scale} dt={dt} next={next}");
                        assert!(beat.phase.is_finite() && beat.rate.is_finite() && beat.swing.is_finite());
                        speed = next;
                    }
                    beat.bend(way, scale, dt, speed, f32::NAN, f32::INFINITY);
                    beat.flies(scale, dt, speed, f32::NAN);
                    assert!(beat.roll.is_finite() && beat.turn.is_finite() && beat.dive.is_finite());
                }
            }
        }
    }
}
