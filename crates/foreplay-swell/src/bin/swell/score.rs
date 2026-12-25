// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Points. The tricks are the ones the engine's surf physics already names.
use foreplay_physics::surf::SurfTrickKind;
use foreplay_swell::ride::Event;

/// Tricks this close together (s) count as one run and are worth more.
const LINK: f32 = 5.0;

#[derive(Clone, Debug, Default)]
pub struct Score {
    pub points: u32,
    pub best: u32,
    /// Tricks in the run so far.
    pub run: u32,
    pub longest_tube: f32,
    /// What was last done, what it was worth and when.
    pub said: Option<(String, u32, f32)>,
    last: f32,
}

impl Score {
    /// A new ride; the best one is kept.
    pub fn again(&self) -> Self {
        Self { best: self.best, ..Default::default() }
    }

    pub fn hear(&mut self, e: Event, now: f32) {
        let (name, worth) = match e {
            Event::Tube(s) => {
                self.longest_tube = self.longest_tube.max(s);
                (format!("{} {s:.1} s", SurfTrickKind::BarrelTube.label()), 120.0 * s + 60.0 * s * s)
            }
            Event::Landed { air, turns, grab } => {
                let whole = (turns + 0.25).floor();
                let kind = match (whole >= 1.0, grab) {
                    (true, true) => SurfTrickKind::GrabSpin,
                    (true, false) => SurfTrickKind::Air360,
                    _ if air > 1.1 => SurfTrickKind::BigAir,
                    _ => SurfTrickKind::LipBoost,
                };
                let name = if whole > 1.0 { format!("{} x{whole:.0}", kind.label()) } else { kind.label().to_owned() };
                (name, 350.0 * air + 600.0 * whole + if grab { 200.0 } else { 0.0 })
            }
            Event::Snap(hard) => ("Snap".to_owned(), 5.0 * hard),
            Event::TookOff | Event::Caught => return,
            Event::Fell => {
                self.best = self.best.max(self.points);
                self.points = 0;
                self.run = 0;
                self.said = Some(("Wipeout".to_owned(), 0, now));
                return;
            }
        };
        self.run = if now - self.last < LINK { self.run + 1 } else { 1 };
        self.last = now;
        let worth = (worth * (1.0 + 0.25 * (self.run - 1).min(12) as f32)) as u32 / 10 * 10;
        self.points += worth;
        self.best = self.best.max(self.points);
        self.said = Some((name, worth, now));
    }
}
