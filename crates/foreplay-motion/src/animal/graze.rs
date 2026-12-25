//! How an animal crops grass: bite after bite, each a little to the side of the
//! last, a pluck of the head to tear it off, and a step on when it has had
//! enough of this spot.
//!
//! Measured:
//! - Cattle: 47 to 69 bites a minute over four years of pasture, 62 on average; 89
//!   of 100 moves to the next spot were one step (10.1017/S1751731114002869).
//! - Horses: 39.5 bites a minute, counted on video (Taylor and others 2025,
//!   10.3390/ani15152273).
//! - On woodland pasture cows took a single bite at 20.3 % of their spots, two
//!   at 19.2 %, three at 15.4 %; mares a single one at 24.3 % ("Differences in
//!   grazing behavior of horses and cattle at the feeding station scale"). So
//!   after every bite the chance to go on is about the same.
//!
//! Guessed: deer as cattle, how far the head goes to the side, how high it
//! plucks and how fast, and how long one that cannot go on waits.

/// How one kind crops.
#[derive(Debug, PartialEq)]
pub struct Grazes {
    /// Bites a minute.
    pub bites: f32,
    /// The chance after a bite that it goes on to the next spot.
    pub leaves: f32,
}

pub const CATTLE: Grazes = Grazes { bites: 62.0, leaves: 0.203 };
pub const HORSE: Grazes = Grazes { bites: 39.5, leaves: 0.243 };

/// How far beside the last bite the next one may be, in radians.
const NEXT: f32 = 0.16;
/// How long it waits for a step that does not come, in seconds.
const WAITS: f32 = 2.0;

/// The head of one that grazes.
#[derive(Clone, Copy, Debug)]
pub struct Grazer {
    dice: u32,
    /// 0 to 1 through this bite.
    phase: f32,
    from: f32,
    to: f32,
    /// How far it still has to go to the next spot, in heights of its hips.
    on: f32,
    waits: f32,
    /// How much it is at it: 0 with its head up, 1 cropping.
    at_it: f32,
}

impl Grazer {
    pub fn new(seed: u32) -> Self {
        Self { dice: seed | 1, phase: 0.5, from: 0.0, to: 0.0, on: 0.0, waits: 0.0, at_it: 0.0 }
    }

    fn roll(&mut self) -> f32 {
        self.dice ^= self.dice << 13;
        self.dice ^= self.dice >> 17;
        self.dice ^= self.dice << 5;
        (self.dice >> 8) as f32 / (1 << 24) as f32
    }

    /// Whether it wants to take a step on. It crops again once it has.
    pub fn on(&self) -> bool {
        self.on > 0.0
    }

    /// How far its head is turned to the side, in radians.
    pub fn side(&self) -> f32 {
        // It goes to the next tuft once this one is off.
        let t = ((self.phase - 0.35) / 0.65).clamp(0.0, 1.0);
        (self.from + (self.to - self.from) * t * t * (3.0 - 2.0 * t)) * self.at_it
    }

    /// 0 with its lips in the grass, 1 at the top of the pluck.
    pub fn pluck(&self) -> f32 {
        let t = (self.phase / 0.45).min(1.0);
        (std::f32::consts::PI * t).sin().powi(2) * self.at_it
    }

    /// `crops`: its head is down to graze. `went`: how far it walked in this
    /// step, in heights of its hips.
    pub fn step(&mut self, dt: f32, by: &Grazes, crops: bool, went: f32) {
        self.at_it += (f32::from(crops) - self.at_it) * (1.0 - (-3.0 * dt).exp());
        if !crops {
            self.on = 0.0;
            return;
        }
        if self.on > 0.0 {
            self.on -= went;
            self.waits += dt;
            if self.waits > WAITS {
                self.on = 0.0;
            }
            return;
        }
        self.phase += dt * by.bites / 60.0;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
            self.from = self.to;
            // The next tuft is beside this one, and seldom further out.
            self.to = 0.85 * self.from + NEXT * (2.0 * self.roll() - 1.0);
            if self.roll() < by.leaves {
                // One step, seldom two.
                self.on = if self.roll() < 0.89 { 0.45 } else { 0.90 };
                self.waits = 0.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 0.01;

    /// Bites a minute while it stands, and the bites of every spot.
    fn day(by: &Grazes) -> (f32, Vec<usize>) {
        let mut g = Grazer::new(7);
        let (mut bites, mut stood, mut here) = (0, 0, 0);
        let mut spots = vec![];
        for _ in 0..3_000_000 {
            let (was, on) = (g.phase, g.on());
            g.step(DT, by, true, if on { 0.005 } else { 0.0 });
            stood += usize::from(!on);
            if g.phase < was {
                bites += 1;
                here += 1;
            }
            if g.on() && !on {
                spots.push(here);
                here = 0;
            }
        }
        (bites as f32 / (stood as f32 * DT) * 60.0, spots)
    }

    #[test]
    fn it_bites_as_often_as_measured() {
        for (by, rate, measured) in [(&CATTLE, 62.0, [0.203, 0.192, 0.154]), (&HORSE, 39.5, [0.243, 0.0, 0.0])] {
            let (bites, spots) = day(by);
            assert!((bites - rate).abs() < 1.0, "{bites} bites a minute");
            for (n, part) in measured.into_iter().enumerate().filter(|m| m.1 > 0.0) {
                let ours = spots.iter().filter(|s| **s == n + 1).count() as f32 / spots.len() as f32;
                assert!((ours - part).abs() < 0.04, "{} bites at {ours} of the spots", n + 1);
            }
        }
    }

    #[test]
    fn its_head_never_jumps() {
        let mut g = Grazer::new(3);
        let (mut side, mut pluck) = (0.0, 0.0);
        for i in 0..200_000 {
            g.step(DT, &CATTLE, i / 3000 % 2 == 0, 0.0);
            assert!((g.side() - side).abs() < 0.02 && (g.pluck() - pluck).abs() < 0.08);
            (side, pluck) = (g.side(), g.pluck());
        }
    }
}
