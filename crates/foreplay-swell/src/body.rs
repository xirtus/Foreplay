// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What the ride costs the surfer: strength and breath, by Oxide's vitals.
//!
//! Pumping, hard turns and launches take strength, easy trim gives it back.
//! Held under by the wave, breath runs out, faster for somebody who fights.

use crate::ride::{Controls, Event, Ride, STEP, State};
use oxide_mst::MstRegistry;
use oxide_mst::vitals::PlayerVitals;

/// Oxide's calm diver loses 4 a second. Rolled over a reef, nobody is calm.
const FIGHT: f32 = 15.0;
/// Tired legs pump again once they have this share back.
const FRESH: f32 = 0.22;

#[allow(missing_debug_implementations)]
pub struct Body {
    pub vitals: PlayerVitals,
    registry: MstRegistry,
    tired: bool,
}

impl Body {
    /// # Errors
    /// When Oxide's own tables do not load.
    pub fn new() -> Result<Self, oxide_mst::MstError> {
        let vitals = PlayerVitals { ambient_temp_c: 24.0, ..Default::default() };
        Ok(Self { vitals, registry: MstRegistry::builtin()?, tired: false })
    }

    /// Strength left, 0 to 1.
    #[must_use]
    pub fn strength(&self) -> f32 {
        (self.vitals.stamina / self.vitals.max_stamina).clamp(0.0, 1.0)
    }

    /// Breath left, 0 to 1.
    #[must_use]
    pub fn breath(&self) -> f32 {
        (self.vitals.oxygen / self.vitals.max_oxygen).clamp(0.0, 1.0)
    }

    /// Too tired to pump until some strength is back.
    #[must_use]
    pub fn tired(&self) -> bool {
        self.tired
    }

    /// What is left of the hands' wishes with the strength there is.
    #[must_use]
    pub fn able(&self, r: &Ride, c: Controls) -> Controls {
        let weak = if self.tired { 0.75 } else { 1.0 };
        let pop = c.pop && (!r.dry() || self.vitals.stamina >= self.vitals.jump_stamina_cost);
        Controls { pump: c.pump && !self.tired, pop, steer: c.steer * weak, ..c }
    }

    /// One step of the ride, after it was made with `c`.
    pub fn step(&mut self, r: &Ride, c: &Controls, events: &[Event]) {
        let v = &mut self.vitals;
        for e in events {
            let cost = match e {
                Event::TookOff => v.jump_stamina_cost,
                Event::Snap(hard) => hard * 0.18,
                _ => 0.0,
            };
            v.spend_stamina(cost.min(v.stamina));
        }
        v.submerged = r.state == State::Down && r.under > 0.15;
        v.oxygen_submerged_drain_per_s = FIGHT * (1.0 + 0.5 * c.steer.max(0.0));
        v.sprinting = r.state == State::Water && c.pump;
        v.resting = r.state == State::Swim;
        v.tick(STEP, &self.registry);
        let s = self.strength();
        self.tired = if self.tired { s < FRESH } else { s < 0.02 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wave::Wave;

    #[test]
    fn pumping_tires_and_easy_trim_rests() {
        let (w, mut b) = (Wave::default(), Body::new().expect("Oxide"));
        let r = Ride::start(&w, 10.0, 9.0);
        let pump = Controls { pump: true, pop: true, ..Default::default() };
        for _ in 0..120 * 9 {
            b.step(&r, &pump, &[]);
        }
        assert!(b.tired() && !b.able(&r, pump).pump && !b.able(&r, pump).pop, "{}", b.strength());
        for _ in 0..120 * 6 {
            b.step(&r, &Controls::default(), &[]);
        }
        assert!(b.able(&r, pump).pump && b.able(&r, pump).pop && b.strength() > 0.4, "{}", b.strength());
    }

    #[test]
    fn breath_runs_down_under_the_wave_and_comes_back_above() {
        let mut b = Body::new().expect("Oxide");
        let mut r = Ride::start(&Wave::default(), 10.0, 9.0);
        (r.state, r.under) = (State::Down, 1.5);
        for _ in 0..240 {
            b.step(&r, &Controls::default(), &[]);
        }
        let low = b.breath();
        assert!(low < 0.75, "{low}");
        (r.state, r.under) = (State::Swim, 0.0);
        for _ in 0..240 {
            b.step(&r, &Controls::default(), &[]);
        }
        assert!(b.breath() > low + 0.2 && !b.vitals.dead);
    }
}
