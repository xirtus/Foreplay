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
//! The wing leads with the arm and the hand follows. Its tip goes as far as
//! was measured, whatever the bones of a body are: the joints are laid out for
//! its own wing ([`Wing`]). While the wings push down they lift the trunk, so
//! it is lowest in the middle of that stroke; the neck takes most of this
//! away from the head.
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
//! * crows (from the magpie): the way down is more than half of the beat, the
//!   wing folds hard on the way up at every speed: Tobalske and Dial 1996 (doi
//!   10.1242/jeb.199.2.263).
//! * how much of the wing stays open on the way up, 0.6 to 0.8 of it in most
//!   birds that are not songbirds, 0.2 to 0.4 in some: Riskin and others 2012
//!   (doi 10.1098/rspb.2012.0346).
//! * taking off and landing against level flight, 8.9 beats a second to 6.6,
//!   203 degrees to 176: pigeon, Berg and Biewener 2010 (doi
//!   10.1242/jeb.038109).
//! * how hard each beat shakes the trunk, in g: frigatebird 1.7, cormorant
//!   1.1, kittiwake 2.0, barn owl 2.4: Krishnan and others 2022 (doi
//!   10.1098/rsif.2022.0168).
//! * the head moves a quarter as much as the trunk: whooper swan, Pete and
//!   others 2015 (doi 10.1098/rsif.2015.0508).

use bevy_math::{FloatExt as _, Quat};
use std::f32::consts::TAU;

/// How much of the trunk's bobbing is left at the head.
pub const HEAD: f32 = 0.25;

/// How a kind beats its wings.
#[derive(Clone, Copy, Debug)]
pub struct Way {
    /// Beats a second on its way, and at its hardest.
    pub beats: [f32; 2],
    /// How much of a beat is the way down.
    pub down: f32,
    /// How far the line from shoulder to wingtip goes from top to bottom, in
    /// degrees, on its way and at its hardest.
    pub stroke: [f32; 2],
    /// How far the middle of the stroke is above level, in degrees: a guess.
    pub high: f32,
    /// How much of its reach the wing keeps half way up, likewise.
    pub open: [f32; 2],
    /// How far forearm and hand go on bending where the arm goes, against
    /// it: a guess.
    pub limp: [f32; 2],
    /// How much of a beat the hand comes after the arm: a guess.
    pub late: f32,
    /// How hard a beat shakes the trunk from top to bottom, in g.
    pub shake: f32,
    /// How the still wing is held against the one of its body at rest, in
    /// degrees: arm up, hand up, and how far it is bent back: a guess.
    pub still: [f32; 3],
}

/// Beats a second of a bird on its way, from its weight in kilograms, its span
/// in metres and the area of its wings in square metres.
#[must_use]
pub fn beats(weight: f32, span: f32, area: f32) -> f32 {
    weight.powf(0.375)
        * 9.81f32.sqrt()
        * span.powf(-23.0 / 24.0)
        * area.powf(-1.0 / 3.0)
        * 1.2f32.powf(-0.375)
}

/// How far the wings of a bird of this span go from top to bottom, in degrees.
#[must_use]
pub fn reach(span: f32) -> f32 {
    67.0 * span.powf(-0.24)
}

const GULL: Way = Way {
    beats: [3.05, 3.9],
    down: 0.50,
    stroke: [62.0, 74.0],
    high: 8.0,
    open: [0.66, 0.60],
    limp: [0.30, 0.62],
    late: 0.12,
    shake: 2.0,
    // Its wrists are bent, and the hands hang a little.
    still: [5.0, -7.0, 14.0],
};

/// The western gull, from the herring gull.
pub const WESTERN_GULL: Way = GULL;

/// The brown pelican: a heavy, slow beat of a wing that stays wide open.
pub const PELICAN: Way = Way {
    beats: [3.01, 3.5],
    stroke: [55.0, 66.0],
    high: 5.0,
    open: [0.76, 0.66],
    limp: [0.26, 0.55],
    late: 0.12,
    shake: 1.5,
    still: [-1.0, -3.0, 6.0],
    ..GULL
};

/// The double-crested cormorant: short stiff wings that never rest.
pub const CORMORANT: Way = Way {
    beats: [5.03, 6.0],
    stroke: [65.0, 76.0],
    high: 6.0,
    open: [0.70, 0.62],
    limp: [0.22, 0.45],
    late: 0.09,
    shake: 1.1,
    still: [0.0, -2.0, 4.0],
    ..GULL
};

/// Terns row with long hands; the trunk goes up and down with every beat.
pub const TERN: Way = Way {
    beats: [3.77, 5.2],
    stroke: [67.0, 84.0],
    high: 12.0,
    open: [0.64, 0.60],
    limp: [0.30, 0.80],
    late: 0.14,
    shake: 2.2,
    still: [3.0, -4.0, 14.0],
    ..GULL
};

/// The magnificent frigatebird: a few deep, slow beats, else it hangs in the
/// air with bent wings.
pub const FRIGATEBIRD: Way = Way {
    beats: [2.24, 2.7],
    stroke: [55.0, 66.0],
    high: 9.0,
    open: [0.66, 0.60],
    limp: [0.36, 0.70],
    late: 0.14,
    shake: 1.7,
    still: [5.0, -8.0, 18.0],
    ..GULL
};

/// The Andean condor: hardly ever beats, and then stiffly, its long fingers
/// bent up.
pub const CONDOR: Way = Way {
    beats: [2.7, 2.9],
    stroke: [52.0, 64.0],
    high: 7.0,
    open: [0.80, 0.70],
    limp: [0.24, 0.50],
    late: 0.11,
    shake: 1.7,
    still: [3.0, 1.0, 0.0],
    ..GULL
};

/// The golden eagle: the bald eagle's 2.72 beats a second for a wing a bit
/// shorter, by [`beats`]; a few deep strokes, then a glide on level wings.
pub const EAGLE: Way = Way {
    beats: [2.9, 3.4],
    down: 0.52,
    stroke: [56.0, 72.0],
    high: 8.0,
    open: [0.66, 0.58],
    limp: [0.32, 0.66],
    late: 0.12,
    shake: 1.8,
    still: [2.0, 0.0, 6.0],
};

/// The turkey vulture (1.55 kg, 2.99 beats a second): loose, deep strokes that
/// look too much for it, and it glides with its wings held up in a V.
pub const VULTURE: Way = Way {
    beats: [2.99, 3.5],
    stroke: [59.0, 72.0],
    high: 12.0,
    open: [0.68, 0.60],
    limp: [0.36, 0.68],
    late: 0.14,
    shake: 1.8,
    still: [11.0, 2.0, 4.0],
    ..EAGLE
};

/// The American crow: rows steadily, and shuts its wings hard on the way up.
pub const CROW: Way = Way {
    beats: [4.8, 6.3],
    down: 0.54,
    stroke: [69.0, 86.0],
    high: 11.0,
    open: [0.52, 0.50],
    limp: [0.32, 0.72],
    late: 0.12,
    shake: 2.0,
    still: [4.0, 0.0, 8.0],
};

/// The great horned owl: broad wings, deep soft beats.
pub const OWL: Way = Way {
    beats: [3.64, 4.4],
    down: 0.52,
    stroke: [62.0, 80.0],
    high: 8.0,
    open: [0.62, 0.55],
    limp: [0.34, 0.70],
    late: 0.13,
    shake: 2.4,
    still: [-1.0, -2.0, 0.0],
};

/// The American flamingo: fast for its size, the wings nearly straight.
pub const FLAMINGO: Way = Way {
    beats: [4.3, 5.0],
    stroke: [61.0, 72.0],
    high: 5.0,
    open: [0.74, 0.64],
    limp: [0.24, 0.50],
    late: 0.10,
    shake: 1.2,
    still: [0.0, -2.0, 3.0],
    ..GULL
};

/// The scarlet macaw: quick beats that stay low, from pointed wings.
pub const MACAW: Way = Way {
    beats: [4.9, 6.2],
    down: 0.52,
    stroke: [66.0, 82.0],
    high: 3.0,
    open: [0.60, 0.54],
    limp: [0.28, 0.66],
    late: 0.11,
    shake: 1.8,
    still: [-2.0, -4.0, 8.0],
};

/// The keel-billed toucan: a burst of whirring beats, then it sinks on open
/// wings.
pub const TOUCAN: Way = Way {
    beats: [9.5, 11.0],
    down: 0.54,
    stroke: [77.0, 92.0],
    high: 10.0,
    open: [0.54, 0.50],
    limp: [0.26, 0.60],
    late: 0.10,
    shake: 2.2,
    still: [2.0, -2.0, 4.0],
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

/// One joint: how far it lifts what hangs on it, and how far it turns that
/// back, in radians.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bend {
    pub up: f32,
    pub back: f32,
}

/// What a wing does at one moment.
#[derive(Clone, Copy, Debug, Default)]
pub struct Limb {
    /// Shoulder, elbow and wrist.
    pub joints: [Bend; 3],
    /// How far the front edge of the hand is turned down.
    pub twist: f32,
    /// How far the hand hangs down along its own length: folded on the way up,
    /// it trails behind and below the wrist.
    pub hang: f32,
    /// How far the air bends the fingertips up.
    pub tip: f32,
    /// How far the trunk is above its way, in metres.
    pub rise: f32,
}

impl Limb {
    /// Shoulder, elbow, wrist and tip of a left wing that lies along +x.
    #[must_use]
    pub fn places(&self, wing: Wing) -> [bevy_math::Vec3; 4] {
        let mut all = [bevy_math::Vec3::ZERO; 4];
        let mut turn = Quat::IDENTITY;
        for (k, (bend, long)) in self.joints.iter().zip(wing.bones).enumerate() {
            turn *= bend.turn(1.0);
            if k == 2 {
                turn *= Quat::from_rotation_z(-self.hang);
            }
            all[k + 1] = all[k] + turn * bevy_math::Vec3::X * long;
        }
        all
    }
}

impl Bend {
    /// The turn itself; `side` is 1 on the left, where the wing lies along
    /// +x, and -1 on the right. Back is -z.
    #[must_use]
    pub fn turn(&self, side: f32) -> Quat {
        Quat::from_rotation_z(self.up * side) * Quat::from_rotation_y(self.back * side)
    }
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Shoulder, elbow and wrist of a wing that is folded: the elbow comes ahead,
/// the wrist goes back.
const FOLD: [f32; 3] = [0.38, -0.62, 1.40];

/// How far a hand hangs for how far it is folded: a guess, from pictures.
const HANG: f32 = 0.42;

/// The most a wing folds in the air.
const TIGHT: f32 = 1.45;

impl Way {
    /// Beats a second when it works so hard, from 0 to 1.
    #[must_use]
    pub fn rate(&self, strain: f32) -> f32 {
        self.beats[0].lerp(self.beats[1], strain)
    }

    /// How far the arm has gone, 1 at the top and -1 at the bottom.
    fn swings(&self, phase: f32) -> f32 {
        let p = phase.rem_euclid(1.0);
        let p = if p < self.down {
            0.5 * p / self.down
        } else {
            0.5 + 0.5 * (p - self.down) / (1.0 - self.down)
        };
        (p * TAU).cos()
    }

    /// How far it has folded its wing: it begins as the wing gets to the
    /// bottom, is shut half way up, and open again at the top.
    fn shuts(&self, phase: f32) -> f32 {
        let up = (phase.rem_euclid(1.0) - self.down) / (1.0 - self.down);
        smooth(-0.16, 0.42, up) * smooth(1.0, 0.52, up)
    }

    /// The wing at `phase` of a beat (0 at the top) that is so full, 0 on
    /// still wings, when it works so hard, each from 0 to 1.
    #[must_use]
    pub fn limb(&self, wing: Wing, phase: f32, full: f32, strain: f32) -> Limb {
        let [arm, fore, hand] = wing.bones;
        let long = arm + fore + hand;
        // How much further the tip goes than the arm, all joints together.
        let [bow, flap] = self.limp;
        let gain = 1.0 + bow * (fore + hand) / long + flap * hand / long;
        // At its middle the hand is behind, so the arm goes a bit further.
        let swing = 0.5 * self.stroke[0].lerp(self.stroke[1], strain).to_radians() / gain * 1.04;
        let shut = full * self.folded(wing, self.open[0].lerp(self.open[1], strain));
        let shut = shut * self.shuts(phase);
        let calm = 1.0 - full;
        let still = self.still.map(f32::to_radians);
        let turn = |late: f32| full * swing * self.swings(phase - late);
        let bent = |k: usize| FOLD[k] * (shut + calm * still[2] / FOLD[2]);
        let joints = [
            Bend {
                up: turn(0.0) + full * self.high.to_radians() + calm * still[0],
                back: bent(0),
            },
            Bend {
                up: bow * turn(0.5 * self.late) - 0.04 * full,
                back: bent(1),
            },
            Bend {
                up: flap * turn(self.late) + calm * still[1],
                back: bent(2),
            },
        ];
        // The hand pulls ahead on the way down and slips through on the way up.
        let quick = self.swings(phase - self.late + 0.25);
        // Up while the wings are down. The push is strongest half way down.
        let round = self.rate(strain) * TAU;
        let push = 0.5 * full * self.shake * 9.81;
        Limb {
            joints,
            twist: -0.20 * full * quick,
            hang: HANG * shut,
            tip: -0.24 * full * self.swings(phase + 0.25) * smooth(1.2, 0.0, shut),
            rise: push / (round * round) * self.swings(phase + 0.25),
        }
    }

    /// How far a wing is folded that keeps so much of its reach.
    #[must_use]
    pub fn folded(&self, wing: Wing, open: f32) -> f32 {
        let long: f32 = wing.bones.iter().sum();
        let keeps = |shut: f32| {
            let mut turned = 0.0;
            let mut out = 0.0;
            for (bone, bend) in wing.bones.iter().zip(FOLD) {
                turned += bend * shut;
                out += bone * turned.cos();
            }
            out / long
        };
        let (mut low, mut high) = (0.0, TIGHT);
        for _ in 0..12 {
            let mid = 0.5 * (low + high);
            if keeps(mid) > open {
                low = mid;
            } else {
                high = mid;
            }
        }
        0.5 * (low + high)
    }
}

#[cfg(test)]
mod tests;
