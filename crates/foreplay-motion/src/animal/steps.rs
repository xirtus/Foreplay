// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How birds go on their two feet.
//!
//! A bird takes longer strides the faster it goes and hardly quicker ones, and
//! each foot is on the ground for less of the stride. There is no jump from
//! the one to the other gait: a walk has both feet on the ground for a moment,
//! a slow run still has one, and only a fast run leaves it.
//!
//! Measured:
//! * strides, and how long a foot stands, of 12 kinds from a quail of 45 g to
//!   ostriches of 80 kg: Bishop and others 2018 (doi
//!   10.1371/journal.pone.0192172). Their rules are [`Way::stride`] and
//!   [`Way::stands`].
//! * king penguins of 11 to 13 kg at 0.39 m/s take 1.27 strides a second and
//!   rock 7 to 9 degrees from side to side: Willener and others 2016 (doi
//!   10.1371/journal.pone.0147784). Their strides are a bit shorter than those
//!   of other birds with such legs.
//! * ostriches walk at 1.0 m/s and run at 4.4 m/s when nobody drives them,
//!   change over at 2 m/s, and take no more than 1.95 strides a second at up
//!   to 11 m/s: Daley and others 2016 (doi 10.1242/jeb.142588).
//!
//! A guess: that a foot stays behind no further than `reach`, which holds at
//! speeds nobody has measured.

/// The most of a stride a foot stands, at a stroll.
const LONGEST: f32 = 0.74;

/// How a kind steps.
#[derive(Clone, Copy, Debug)]
pub struct Way {
    /// Its weight in kilograms, and how high its hips are when it stands, in
    /// metres.
    pub weight: f32,
    pub hip: f32,
    /// How long its strides are against those of other birds, at no speed.
    pub shy: f32,
    /// How far the ground goes by under one foot at most, in hip heights.
    pub reach: f32,
    /// How far the trunk leans over the foot it stands on, in radians.
    pub rocks: f32,
}

/// The ostrich.
pub const OSTRICH: Way = Way {
    weight: 74.0,
    hip: 1.13,
    shy: 1.0,
    reach: 1.35,
    rocks: 0.030,
};

/// The king penguin.
pub const KING_PENGUIN: Way = Way {
    weight: 12.0,
    hip: 0.25,
    shy: 0.83,
    reach: 1.35,
    rocks: 0.074,
};

/// The emperor penguin, after the king.
pub const EMPEROR_PENGUIN: Way = Way {
    weight: 24.0,
    hip: 0.32,
    ..KING_PENGUIN
};

/// The African penguin, after the king.
pub const AFRICAN_PENGUIN: Way = Way {
    weight: 3.0,
    hip: 0.17,
    ..KING_PENGUIN
};

impl Way {
    /// Speed as its legs feel it: 1 is what a fall from its hips would give.
    fn pace(&self, speed: f32) -> f32 {
        speed.max(0.0) / (9.81 * self.hip).sqrt()
    }

    /// Metres it gets ahead with two steps at that speed.
    #[must_use]
    pub fn stride(&self, speed: f32) -> f32 {
        let heavy = self.weight.log10();
        let more = 1.4957 - 0.2226 * heavy;
        let least = (1.2004 - 0.1058 * heavy) * self.shy;
        self.hip * (more * self.pace(speed) + least)
    }

    /// How much of a stride each foot is on the ground at that speed.
    #[must_use]
    pub fn stands(&self, speed: f32) -> f32 {
        let part = 0.5278 * self.pace(speed).max(0.02).powf(-0.3651);
        // Whichever is least, without a corner: a foot in the air goes by it.
        [part, LONGEST, self.reach * self.hip / self.stride(speed)]
            .map(|a| a.powi(-10))
            .iter()
            .sum::<f32>()
            .powf(-0.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_king_penguin_steps_as_measured() {
        let rate = 0.389 / KING_PENGUIN.stride(0.389);
        assert!((rate - 1.27).abs() < 0.08, "{rate} strides a second");
    }

    #[test]
    fn an_ostrich_steps_as_measured() {
        for speed in [4.35, 8.0, 11.3] {
            let rate = speed / OSTRICH.stride(speed);
            assert!(rate < 2.2, "{rate} strides a second at {speed}");
        }
        // It walks with both feet down for a moment, trots with one, and flies.
        assert!(OSTRICH.stands(1.0) > 0.6);
        assert!(OSTRICH.stands(2.5) > 0.5);
        assert!(OSTRICH.stands(5.0) < 0.5);
        assert!(OSTRICH.stands(16.0) > 0.18);
    }

    /// The faster, the longer the stride and the shorter the stand.
    #[test]
    fn strides_only_grow() {
        for way in [OSTRICH, KING_PENGUIN, EMPEROR_PENGUIN, AFRICAN_PENGUIN] {
            for i in 0..60 {
                let (a, b) = (0.1 * i as f32, 0.1 * (i + 1) as f32);
                assert!(way.stride(b) > way.stride(a));
                assert!(way.stands(b) <= way.stands(a));
            }
        }
    }
}
