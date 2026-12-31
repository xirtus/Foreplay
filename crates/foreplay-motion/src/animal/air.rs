// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How birds beat their wings.
//!
//! A bird on its way changes its beat only a little. What tells one kind from
//! the next is how often it beats, how far its wingtips go, how small it folds
//! the wing on the way up, and how it takes turns between beating and gliding.
//! When it is slow, as it leaves or comes in to land, it beats faster and
//! wider and folds more ([`Way::beats`], [`Way::stroke`], `strain`).
//!
//! What the joints do is taken from films of real birds, traced picture by
//! picture ([`Film`]): the arm goes down first with the hand still up, the hand
//! hangs and sweeps ahead at the bottom, and on the way up the wrist leads
//! while the hand trails below and behind it, until it flicks open at the top.
//! A kind that nobody has traced takes the film of the bird most like it, and
//! goes as far as a bird of its span does ([`reach`]). The trunk is highest
//! after the way down; the neck takes some of this away from the head.
//!
//! Measured, unless a constant says "a guess":
//! * beats a second: 32 kinds, with herring gull 3.05, brown pelican 3.01,
//!   double-crested cormorant 5.03, magnificent frigatebird 2.24, turkey
//!   vulture 2.99, bald eagle 2.72: Pennycuick
//!   1990 (doi 10.1242/jeb.150.1.171). For kinds not measured, [`beats`]: from
//!   weight, span and wing area, Pennycuick 1996 (doi
//!   10.1242/jeb.199.7.1613).
//! * Andean condor 2.7, beating 1.3 % of its time in the air: Williams and
//!   others 2020 (doi 10.1073/pnas.1907360117).
//! * how far the wings go, [`reach`], 60 kinds: Nudds, Taylor and Thomas 2004
//!   (doi 10.1098/rspb.2004.2838).
//! * the joints of a gull, a crane and a goose from in front, as two rods:
//!   Liu, Kuykendoll, Rhew and Jones 2004, "Avian Wings", AIAA 2004-2186
//!   (ntrs.nasa.gov/citations/20040075526).
//! * the joints of a Dalmatian pelican: measured for this with Rushes in a slow
//!   film, two beats with both wings, arm to 3 to 6 degrees, hand to 5 to 7.
//! * how its arm and hand turn their front edges: from how broad both wings look
//!   in 10 pictures of one beat, solved together with its heading and its bank
//!   of 10 degrees; the lines miss single pictures by up to 11 degrees at the
//!   arm and 20 at the hand. They dip on the way down and turn up by 40 to 60
//!   degrees as the wing starts to rise.
//! * a pelican with a camera on its beak beats 3.0 times a second, 3.25 just
//!   after it took off, and holds its head level all the time.
//! * how much the beats of a kind differ, [`Way::vary`]: Pennycuick 1990.
//! * crows (from the magpie): the wing folds hard on the way up at every
//!   speed: Tobalske and Dial 1996 (doi 10.1242/jeb.199.2.263).
//! * taking off and landing against level flight, 8.9 beats a second to 6.6,
//!   203 degrees to 176: pigeon, Berg and Biewener 2010 (doi
//!   10.1242/jeb.038109).
//! * how hard each beat shakes the trunk, in g: frigatebird 1.7, cormorant
//!   1.1, kittiwake 2.0, barn owl 2.4: Krishnan and others 2022 (doi
//!   10.1098/rsif.2022.0168).
//! * the head moves a quarter as much as the trunk: whooper swan, Pete and
//!   others 2015 (doi 10.1098/rsif.2015.0508).

use bevy_math::{FloatExt as _, Quat, Vec3};
use std::f32::consts::TAU;

#[inline]
fn safe_finite(x: f32, fallback: f32) -> f32 {
    if x.is_finite() { x } else { fallback }
}

#[inline]
fn safe_pos(x: f32, min_val: f32, fallback: f32) -> f32 {
    if x.is_finite() && x > 0.0 {
        x.max(min_val)
    } else if x.is_finite() {
        min_val
    } else {
        fallback
    }
}

#[inline]
fn safe_unit(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// How the wings of a real bird went through one beat, from 0 at the top. Each
/// line is a mean, then sine and cosine of the beat, of twice the beat, and so
/// on; angles in degrees against the trunk.
#[derive(Debug)]
pub struct Film {
    /// From shoulder to wrist: above level, and back of straight out.
    pub arm: [&'static [f32]; 2],
    /// How far the wrist is from the shoulder, against a straight arm.
    pub reach: &'static [f32],
    /// From wrist to wingtip, as the arm.
    pub hand: [&'static [f32]; 2],
    /// How far the front edge of arm and hand is turned up.
    pub turn: [&'static [f32]; 2],
    /// Where in its lines the wingtip is at the top, and how much of the beat
    /// is the way down from there.
    pub top: f32,
    pub down: f32,
    /// How far the line from shoulder to wingtip goes from top to bottom, and
    /// the span of that bird in metres.
    pub range: f32,
    pub span: f32,
}

const PELICAN_ARM_BACK: &[f32] = &[1.43, -3.62, 9.02, 0.88, 1.09, 0.65, -0.33];
const PELICAN_TURN: [&[f32]; 2] = [
    &[11.1, -16.4, 1.3, 6.3, -11.7],
    &[11.5, -27.0, 5.5, 4.1, -17.7],
];
/// Feathers hide the elbow, so only the shape of this line is measured. That a
/// wing at its longest reaches 0.965 of a straight one is a guess.
const PELICAN_REACH: &[f32] = &[0.906, 0.061, 0.054, -0.025, 0.002];

/// A Dalmatian pelican that flaps low over a lake.
pub static PELICAN_FILM: Film = Film {
    arm: [
        &[9.00, -10.35, 21.79, -2.58, -5.32, 0.35, 0.90],
        PELICAN_ARM_BACK,
    ],
    reach: PELICAN_REACH,
    hand: [
        &[-10.99, 26.09, 26.11, -5.97, 5.95, 0.09, 0.04],
        &[6.50, 6.32, 18.58, -10.91, 2.92, -1.83, -1.59],
    ],
    turn: PELICAN_TURN,
    top: 0.0,
    down: 0.59,
    range: 54.7,
    span: 3.0,
};

/// A gull. In this and the next two the arm does not bend or sweep, and
/// nothing turns: that is the pelican's.
pub static GULL_FILM: Film = Film {
    arm: [&[8.465, -8.537, 17.880, 1.090, -4.588], PELICAN_ARM_BACK],
    reach: PELICAN_REACH,
    hand: [
        &[-8.843, 2.475, 27.493, -0.223, -1.570],
        &[38.418, -28.055, 0.766, -4.103, 3.013],
    ],
    turn: PELICAN_TURN,
    top: 0.978,
    down: 0.486,
    range: 41.9,
    span: 1.36,
};

/// A crane.
pub static CRANE_FILM: Film = Film {
    arm: [&[8.307, -4.452, 25.391, -1.809, -0.589], PELICAN_ARM_BACK],
    reach: PELICAN_REACH,
    hand: [
        &[-8.760, 12.889, 29.398, 1.894, 3.923],
        &[32.231, -8.600, -0.343, 15.221, 2.691],
    ],
    turn: PELICAN_TURN,
    top: 0.008,
    down: 0.484,
    range: 51.7,
    span: 2.2,
};

/// A bar-headed goose.
pub static GOOSE_FILM: Film = Film {
    arm: [&[12.253, -3.715, 21.187, -0.643, -2.305], PELICAN_ARM_BACK],
    reach: PELICAN_REACH,
    hand: [
        &[-7.834, 14.966, 28.572, -1.990, 3.845],
        &[13.524, 4.749, 1.252, 4.314, -6.302],
    ],
    turn: PELICAN_TURN,
    top: 0.016,
    down: 0.536,
    range: 51.1,
    span: 1.5,
};

/// The value of a line of a [`Film`], and how far it is from its mean.
fn line(of: &[f32], phase: f32) -> (f32, f32) {
    let p = safe_finite(phase, 0.0);
    let off = of[1..]
        .chunks_exact(2)
        .enumerate()
        .map(|(k, c)| {
            let (s, o) = (p * TAU * (k + 1) as f32).sin_cos();
            c[0] * s + c[1] * o
        })
        .sum();
    (of[0], off)
}

/// How a kind beats its wings.
#[derive(Clone, Copy, Debug)]
pub struct Way {
    /// Beats a second on its way, and at its hardest.
    pub beats: [f32; 2],
    /// How much the beats differ from one to the next: a share of them.
    pub vary: f32,
    /// What its joints do, and how much harder than there it folds the hand.
    pub film: &'static Film,
    pub folds: f32,
    /// Its span in metres: small birds beat wider than large ones.
    pub span: f32,
    /// How far the fingertips bend up under the load, in radians: from the
    /// film for the pelican (its hand curves by about 30 degrees in all, 12 of
    /// them made in), a guess for the others.
    pub limp: f32,
    /// How hard a beat shakes the trunk from top to bottom, in g, and how much
    /// of that is left at the head.
    pub shake: f32,
    pub head: f32,
    /// How the still wing is held against the one of its body at rest, in
    /// degrees: arm up, hand up, and how far it is bent back: a guess for all
    /// but the pelican.
    pub still: [f32; 3],
    /// How many degrees more it bends its gliding wings for each metre a
    /// second of wind.
    pub tucks: f32,
}

/// Beats a second of a bird on its way, from its weight in kilograms, its span
/// in metres and the area of its wings in square metres.
#[must_use]
pub fn beats(weight: f32, span: f32, area: f32) -> f32 {
    let w = safe_pos(weight, 1e-4, 1.0);
    let s = safe_pos(span, 1e-4, 1.0);
    let a = safe_pos(area, 1e-4, 1.0);
    w.powf(0.375)
        * 9.81f32.sqrt()
        * s.powf(-23.0 / 24.0)
        * a.powf(-1.0 / 3.0)
        * 1.2f32.powf(-0.375)
}

/// How far the wings of a bird of this span go from top to bottom, in degrees.
#[must_use]
pub fn reach(span: f32) -> f32 {
    let s = safe_pos(span, 1e-4, 1.0);
    67.0 * s.powf(-0.24)
}

const GULL: Way = Way {
    beats: [3.05, 3.9],
    vary: 0.042,
    film: &GULL_FILM,
    folds: 1.0,
    span: 1.36,
    limp: 0.20,
    shake: 2.0,
    head: 0.5,
    // Its wrists are bent, and the hands hang a little.
    still: [5.0, -7.0, 14.0],
    // Harvey and others 2019 (doi 10.1098/rsif.2018.0641).
    tucks: 0.61,
};

/// The western gull, from the herring gull.
pub const WESTERN_GULL: Way = GULL;

/// The brown pelican: a heavy, slow beat.
pub const PELICAN: Way = Way {
    beats: [3.01, 3.5],
    vary: 0.036,
    film: &PELICAN_FILM,
    span: 2.26,
    limp: 0.32,
    shake: 1.5,
    // From the Dalmatian pelican's glides, both wings together so that a lean
    // falls out: the arms go up by 5 to 8 degrees, and from the wrist to the
    // tip it goes down again by 2 to 7 though the fingers bend up.
    still: [7.0, -43.0, 6.0],
    tucks: 0.0,
    ..GULL
};

/// The double-crested cormorant: beats as steadily as a goose.
pub const CORMORANT: Way = Way {
    beats: [5.03, 6.0],
    vary: 0.027,
    film: &GOOSE_FILM,
    span: 1.16,
    shake: 1.1,
    still: [0.0, -2.0, 4.0],
    tucks: 0.0,
    ..GULL
};

/// Terns, cousins of the gulls: no two beats are alike (the royal tern's).
pub const TERN: Way = Way {
    beats: [3.77, 5.2],
    vary: 0.091,
    span: 0.86,
    shake: 2.2,
    still: [3.0, -4.0, 14.0],
    ..GULL
};

/// The magnificent frigatebird: a few deep, slow beats, else it hangs in the
/// air with bent wings.
pub const FRIGATEBIRD: Way = Way {
    beats: [2.24, 2.7],
    vary: 0.022,
    span: 2.29,
    shake: 1.7,
    still: [5.0, -8.0, 18.0],
    tucks: 0.0,
    ..GULL
};

/// The Andean condor: hardly ever beats, its long fingers bent up.
pub const CONDOR: Way = Way {
    beats: [2.7, 2.9],
    vary: 0.026,
    film: &CRANE_FILM,
    span: 2.9,
    limp: 0.32,
    shake: 1.7,
    still: [3.0, 1.0, 0.0],
    tucks: 0.0,
    ..GULL
};

/// The golden eagle: the bald eagle's 2.72 beats a second for a wing a bit
/// shorter, by [`beats`]; a few deep strokes, then a glide on level wings.
pub const EAGLE: Way = Way {
    beats: [2.9, 3.4],
    vary: 0.013,
    span: 2.16,
    shake: 1.8,
    still: [2.0, 0.0, 6.0],
    ..CONDOR
};

/// The sandhill crane (4.3 kg, 2.02 m), its beats by [`beats`] with a wing of
/// 0.6 m2, which is a guess: it rows on steadily, and circles without a beat.
pub const SANDHILL: Way = Way {
    beats: [3.0, 3.5],
    span: 2.02,
    still: [3.0, 0.0, 3.0],
    ..CONDOR
};

/// The greater roadrunner (0.38 kg, 0.56 m), its beats by [`beats`] with a wing
/// of 0.05 m2, which is a guess: it flies only to get away, a few quick strokes
/// and a glide down.
pub const ROADRUNNER: Way = Way {
    beats: [9.6, 11.0],
    vary: 0.03,
    span: 0.56,
    shake: 1.4,
    still: [4.0, 0.0, 6.0],
    ..CONDOR
};

/// The mallard (1.1 kg, 0.92 m), its beats by [`beats`] with a wing of 0.10 m2.
pub const MALLARD: Way = Way {
    beats: [8.8, 9.6],
    vary: 0.03,
    span: 0.92,
    shake: 1.6,
    still: [3.0, -3.0, 6.0],
    ..CONDOR
};

/// The greylag goose (3.3 kg, 1.65 m), its beats by [`beats`] with a wing of 0.28 m2.
pub const GREYLAG: Way = Way {
    beats: [4.5, 5.2],
    vary: 0.03,
    span: 1.65,
    shake: 1.6,
    still: [3.0, -2.0, 6.0],
    ..CONDOR
};

/// The wild turkey (7.5 kg, 1.36 m), its beats by [`beats`] with a wing of 0.42 m2,
/// a guess: bursts of hard strokes, then a glide.
pub const GOBBLER: Way = Way {
    beats: [6.3, 7.2],
    vary: 0.03,
    span: 1.36,
    shake: 1.6,
    still: [5.0, 0.0, 5.0],
    ..CONDOR
};

/// The red-tailed hawk (1.05 kg, 1.28 m), its beats by [`beats`]: soars on
/// wings held a little up, and flies off with a few stiff strokes and a glide.
pub const HAWK: Way = Way {
    beats: [4.0, 4.7],
    vary: 0.02,
    span: 1.28,
    shake: 1.6,
    still: [5.0, 1.0, 4.0],
    ..CONDOR
};

/// The turkey vulture (1.55 kg, 2.99 beats a second): it glides with its wings
/// held up in a V.
pub const VULTURE: Way = Way {
    beats: [2.99, 3.5],
    vary: 0.026,
    span: 1.69,
    shake: 1.8,
    still: [11.0, 2.0, 4.0],
    ..CONDOR
};

/// The white-backed vulture (5.38 kg, 2.18 m, 0.69 m2: Pennycuick 1971), its
/// beats by [`beats`]: soars on level wings with the fingers bent up.
pub const GRIFFON: Way = Way {
    beats: [2.9, 3.4],
    vary: 0.026,
    span: 2.18,
    shake: 1.8,
    still: [3.0, 1.0, 2.0],
    ..CONDOR
};

/// The American crow: rows steadily, and shuts its wings hard on the way up.
pub const CROW: Way = Way {
    beats: [4.8, 6.3],
    vary: 0.05,
    folds: 1.25,
    span: 0.92,
    limp: 0.28,
    still: [4.0, 0.0, 8.0],
    tucks: 0.0,
    ..GULL
};

/// The great horned owl: broad wings, deep soft beats.
pub const OWL: Way = Way {
    beats: [3.64, 4.4],
    vary: 0.05,
    span: 1.30,
    limp: 0.28,
    shake: 2.4,
    still: [-1.0, -2.0, 0.0],
    tucks: 0.0,
    ..GULL
};

/// The American flamingo: fast for its size, as steady as a goose.
pub const FLAMINGO: Way = Way {
    beats: [4.3, 5.0],
    vary: 0.05,
    film: &GOOSE_FILM,
    span: 1.42,
    shake: 1.2,
    // As the whooper swan's.
    head: 0.25,
    still: [0.0, -2.0, 3.0],
    tucks: 0.0,
    ..GULL
};

/// The scarlet macaw: quick beats of pointed wings.
pub const MACAW: Way = Way {
    beats: [4.9, 6.2],
    vary: 0.05,
    span: 1.04,
    shake: 1.8,
    still: [-2.0, -4.0, 8.0],
    tucks: 0.0,
    ..GULL
};

/// The keel-billed toucan: a burst of whirring beats, then it sinks on open
/// wings.
pub const TOUCAN: Way = Way {
    beats: [9.5, 11.0],
    vary: 0.05,
    span: 0.54,
    shake: 2.2,
    still: [2.0, -2.0, 4.0],
    tucks: 0.0,
    ..GULL
};

/// How a bird flies under water: with both strokes of a wing that has become a
/// flipper.
#[derive(Clone, Copy, Debug)]
pub struct Diver {
    /// Metres a second on its way, and beats a second at that speed.
    pub speed: f32,
    pub beats: f32,
}

/// Emperor and king penguins: Sato and others 2010 (doi
/// 10.1098/rspb.2009.1515).
pub const EMPEROR_PENGUIN: Diver = Diver {
    speed: 2.2,
    beats: 1.47,
};
pub const KING_PENGUIN: Diver = Diver {
    speed: 2.1,
    beats: 1.55,
};

/// The African penguin of 3 kg, by the rule for all who swim with flippers,
/// 3.56 beats a second times its weight to the power of -0.29: Sato and others
/// 2007 (doi 10.1098/rspb.2006.0005). They all swim at about 2 m/s.
pub const AFRICAN_PENGUIN: Diver = Diver {
    speed: 2.0,
    beats: 2.59,
};

/// How long the parts of one wing are, in metres: upper arm, forearm, and the
/// hand with its feathers.
#[derive(Clone, Copy, Debug)]
pub struct Wing {
    pub bones: [f32; 3],
}

/// One joint: how far it lifts what hangs on it, how far it turns that back,
/// and how far it turns its front edge up, in radians.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bend {
    pub up: f32,
    pub back: f32,
    pub roll: f32,
}

/// What a wing does at one moment.
#[derive(Clone, Copy, Debug, Default)]
pub struct Limb {
    /// The turns of shoulder, elbow and wrist of a left wing.
    pub joints: [Quat; 3],
    /// How far the air bends the fingertips up.
    pub tip: f32,
    /// How far the trunk is above its way, in metres, and how far its nose
    /// goes up, in radians.
    pub rise: f32,
    pub nod: f32,
}

/// What a gliding bird does all the time to stay on the air. Angles in radians.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Float {
    /// How far the left and the right arm are above where they are held, and
    /// the hands above the arms.
    pub arms: [f32; 2],
    pub hands: [f32; 2],
    /// How far it draws its wings in, 0 when they are spread.
    pub draws: f32,
    /// How far it leans to its left, and how far its nose is up.
    pub roll: f32,
    pub nod: f32,
    /// How far its trunk is above its way, as a share of its span.
    pub heave: f32,
}

/// How much each of these goes to and fro (one standard deviation) and how many
/// beats that takes: pelicans that glide in two films, one of a white pelican
/// with a camera on its bill, at life speed. Arms 1.1 to 1.7 degrees in 0.45 to
/// 0.53 s, hands 0.9 to 1.8 in 0.40 to 0.53, all of the bird 1.7 degrees and
/// 0.8 % of its span in 0.7 to 0.76 s, while it beats 3 times a second. That
/// other birds do it as much, each at the pace of its own beat, is a guess.
const ARMS: [f32; 2] = [1.4, 1.5];
const HANDS: [f32; 2] = [1.5, 1.4];
const ROLLS: [f32; 2] = [1.7, 2.1];
const HEAVES: [f32; 2] = [0.008, 2.2];
/// The wings draw in by up to a tenth of the span in the last of three glides
/// of the Dalmatian pelican. How often is a guess, and so is all of the nose.
const DRAWS: [f32; 2] = [0.13, 7.0];
const NODS: [f32; 2] = [0.8, 4.0];
/// How much of what one wing does the other one does too: a guess.
const BOTH: f32 = 0.6;

/// A line that goes to and fro about once a unit of `x` and never comes back to
/// the same: 0 on average, with a standard deviation of 1.
fn drift(x: f32, own: f32) -> f32 {
    if !x.is_finite() || !own.is_finite() {
        return 0.0;
    }
    [0.40f32, 0.75, 1.10, 1.45]
        .into_iter()
        .enumerate()
        .map(|(k, quick)| ((x * quick + own * (1.7 + k as f32) + 0.31 * k as f32) * TAU).sin())
        .sum::<f32>()
        * 0.5f32.sqrt()
}

impl Limb {
    /// Shoulder, elbow, wrist and tip of a left wing that lies along +x.
    #[must_use]
    pub fn places(&self, wing: Wing) -> [Vec3; 4] {
        let mut all = [Vec3::ZERO; 4];
        let mut turn = Quat::IDENTITY;
        for (k, (joint, long)) in self.joints.iter().zip(wing.bones).enumerate() {
            let j = if joint.is_finite() && joint.length_squared() > 1e-12 {
                joint.normalize()
            } else {
                Quat::IDENTITY
            };
            let len = if long.is_finite() { long.max(0.0) } else { 0.0 };
            turn = (turn * j).normalize();
            all[k + 1] = all[k] + turn * Vec3::X * len;
        }
        all
    }
}

/// The same turn on the other wing.
#[must_use]
pub fn mirrored(turn: Quat) -> Quat {
    if !turn.is_finite() || turn.length_squared() <= 1e-12 {
        return Quat::IDENTITY;
    }
    Quat::from_xyzw(turn.x, -turn.y, -turn.z, turn.w)
}

impl Bend {
    /// The turn itself; `side` is 1 on the left, where the wing lies along
    /// +x, and -1 on the right. Back is -z.
    #[must_use]
    pub fn turn(&self, side: f32) -> Quat {
        let s = safe_finite(side, 1.0);
        let up = safe_finite(self.up, 0.0);
        let back = safe_finite(self.back, 0.0);
        let roll = safe_finite(self.roll, 0.0);
        (Quat::from_rotation_z(up * s)
            * Quat::from_rotation_y(back * s)
            * Quat::from_rotation_x(-roll))
        .normalize()
    }
}

/// Shoulder, elbow and wrist of a wing that is folded: the elbow comes ahead,
/// the wrist goes back.
const FOLD: [f32; 3] = [0.38, -0.62, 1.40];

/// How much wider a beat is at its hardest: 203 degrees for 176.
const HARD: f32 = 1.15;

/// When in a beat the trunk is highest and its nose is up, and how far that
/// goes up: from the pelican.
const HIGHEST: f32 = 0.62;
const NOD: f32 = 0.018;

impl Way {
    /// Beats a second when it works so hard, from 0 to 1.
    #[must_use]
    pub fn rate(&self, strain: f32) -> f32 {
        self.beats[0].lerp(self.beats[1], safe_unit(strain))
    }

    /// How far the line to its wingtip goes from top to bottom, in degrees.
    #[must_use]
    pub fn stroke(&self, strain: f32) -> f32 {
        self.film.range * self.wider(strain)
    }

    fn wider(&self, strain: f32) -> f32 {
        reach(self.span) / reach(self.film.span) * 1.0f32.lerp(HARD, safe_unit(strain))
    }

    /// What it does to stay on the air after so many seconds; `own` sets one
    /// bird apart from the others.
    #[must_use]
    pub fn floats(&self, time: f32, own: f32) -> Float {
        let t = safe_finite(time, 0.0);
        let o = safe_finite(own, 0.0);
        let line = |[much, beats]: [f32; 2], k: f32| {
            // Each at a pace of its own, or they would go together.
            let pace = self.beats[0] / beats.max(1e-4) * (1.0 + 0.08 * (2.4 * k).sin());
            much * drift(t * pace, o + 0.137 * k)
        };
        let apart = (1.0 - BOTH * BOTH).sqrt();
        let pair = |of, k: f32| {
            let both = BOTH * line(of, k);
            [1.0, 2.0].map(|n| (both + apart * line(of, k + n)).to_radians())
        };
        Float {
            arms: pair(ARMS, 1.0),
            hands: pair(HANDS, 4.0),
            draws: 0.5 * DRAWS[0] * (1.0 + line([0.8, DRAWS[1]], 7.0)).max(0.0),
            roll: line(ROLLS, 8.0).to_radians(),
            nod: line(NODS, 9.0).to_radians(),
            heave: line(HEAVES, 10.0),
        }
    }

    /// How a bird goes over from a glide to its beats and back, as pelicans do
    /// on film: the wings go down from where they are held, at once and all
    /// the way, and they stop where they pass there on the way up.
    #[must_use]
    pub fn starts(&self) -> f32 {
        0.45 * self.film.down
    }

    /// Whether a beat may end here, `step` further on than before.
    #[must_use]
    pub fn ends(&self, phase: f32, step: f32) -> bool {
        if !phase.is_finite() {
            return false;
        }
        let s = safe_finite(step, 0.0);
        let up = self.film.down + 0.35 * (1.0 - self.film.down);
        (up..up + s.max(0.1)).contains(&phase)
    }

    /// Its joints as filmed, at `phase` of a beat.
    fn filmed(&self, wing: Wing, phase: f32, wide: f32) -> [Quat; 3] {
        let film = self.film;
        let p = safe_finite(phase, 0.0) + film.top;
        let w = safe_finite(wide, 1.0);
        let up = |of| {
            let (mean, off) = line(of, p);
            (mean + w * off).to_radians()
        };
        let back = |of, k: f32| {
            let (mean, off) = line(of, p);
            (k * (mean + off)).to_radians()
        };
        let upper = if wing.bones[0].is_finite() { wing.bones[0].max(0.0) } else { 0.0 };
        let fore = if wing.bones[1].is_finite() { wing.bones[1].max(0.0) } else { 0.0 };
        let (mean, off) = line(film.reach, p);
        let far = (mean + off).clamp(0.0, 0.985) * (upper + fore);
        // A triangle of shoulder, elbow and wrist, the elbow behind.
        // Guard against zero-length bones and floating-point drift past [-1, 1].
        let corner = |a: f32, b: f32, c: f32| {
            let denom = 2.0 * a * b;
            if denom.is_finite() && denom > 1e-12 && c.is_finite() {
                ((a * a + b * b - c * c) / denom).clamp(-1.0, 1.0).acos()
            } else {
                0.0
            }
        };
        let at = [corner(upper, far, fore), corner(fore, far, upper)];
        let turn = |of: [&'static [f32]; 2], roll, k| {
            Bend {
                up: up(of[0]),
                back: back(of[1], k),
                roll: back(roll, 1.0),
            }
            .turn(1.0)
        };
        // The arm turns as one, its elbow with it.
        let arm = turn(film.arm, film.turn[0], 1.0);
        let hand = turn(film.hand, film.turn[1], self.folds);
        let fore_q = arm * Quat::from_rotation_y(-at[1]);
        [
            (arm * Quat::from_rotation_y(at[0])).normalize(),
            Quat::from_rotation_y(-at[0] - at[1]).normalize(),
            (fore_q.inverse() * hand).normalize(),
        ]
    }

    /// The wing at `phase` of a beat (0 at the top) that is so full, 0 on
    /// still wings, when it works so hard, each from 0 to 1.
    #[must_use]
    pub fn limb(&self, wing: Wing, phase: f32, full: f32, strain: f32) -> Limb {
        let phase = safe_finite(phase, 0.0);
        let full = safe_unit(full);
        let strain = safe_unit(strain);
        let [up, hand, bent] = self.still.map(f32::to_radians);
        let still = [(up, 0), (0.0, 1), (hand, 2)].map(|(up, k)| {
            Bend {
                up,
                back: FOLD[k] * bent / FOLD[2],
                roll: 0.0,
            }
            .turn(1.0)
        });
        let beat = self.filmed(wing, phase, self.wider(strain));
        let mut joints = still;
        for (j, b) in joints.iter_mut().zip(beat) {
            *j = j.slerp(b, full).normalize();
        }
        // 1 where a bird pushes hardest, half way down, and -1 on the way up.
        let push = |phase: f32| {
            let down = self.film.down.clamp(1e-4, 1.0 - 1e-4);
            let p = phase.rem_euclid(1.0);
            if p < down {
                (0.5 * p / down * TAU).sin()
            } else {
                -(0.5 * (p - down) / (1.0 - down) * TAU).sin()
            }
        };
        let round = self.rate(strain) * TAU;
        let round2 = (round * round).max(1e-6);
        let sway = ((phase - HIGHEST) * TAU).cos();
        Limb {
            joints,
            tip: self.limp * full * (0.45 + 0.55 * push(phase + 0.04)),
            rise: 0.5 * full * self.shake * 9.81 / round2 * sway,
            nod: -NOD * full * sway,
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod guard_tests {
    use super::*;

    #[test]
    fn guards_degenerate_scales_and_non_finite_phases() {
        let ways = [
            PELICAN,
            WESTERN_GULL,
            CORMORANT,
            TERN,
            FRIGATEBIRD,
            CONDOR,
            EAGLE,
            CROW,
            OWL,
            FLAMINGO,
        ];
        for scale in [0.0f32, -1.0, f32::NAN, f32::INFINITY, 1e-8, 1.0] {
            assert!(reach(scale).is_finite());
            assert!(beats(scale, scale, scale).is_finite());
        }
        assert!(mirrored(Quat::NAN).is_finite());
        assert!(Bend { up: f32::NAN, back: f32::INFINITY, roll: f32::NEG_INFINITY }.turn(f32::NAN).is_finite());

        for way in ways {
            for dt in [0.0f32, -1.0, f32::NAN, f32::INFINITY, 0.25] {
                assert!(!way.ends(f32::NAN, dt));
                let fl = way.floats(dt, dt);
                assert!(fl.arms.iter().all(|v| v.is_finite()));
                assert!(fl.hands.iter().all(|v| v.is_finite()));
                assert!(fl.draws.is_finite() && fl.roll.is_finite() && fl.nod.is_finite() && fl.heave.is_finite());
                assert!(way.rate(dt).is_finite());
                assert!(way.stroke(dt).is_finite());

                for scale in [0.0f32, -1.0, f32::NAN, 1e-8, 1.0] {
                    let wing = Wing { bones: [0.3 * scale, 0.32 * scale, 0.38 * scale] };
                    let limb = way.limb(wing, dt, dt, dt);
                    assert!(limb.joints.iter().all(|q| q.is_finite()));
                    assert!(limb.tip.is_finite() && limb.rise.is_finite() && limb.nod.is_finite());
                    let pts = limb.places(wing);
                    assert!(pts.iter().all(|p| p.is_finite()));
                }
            }
        }
    }
}
