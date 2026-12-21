// SPDX-License-Identifier: MPL-2.0

use foreplay_audio::modal_graph::CausalScrapeContact;
use foreplay_gameplay::SIM_DT;
use foreplay_platform::RumbleEffect;

/// Audio and haptic outputs from one solved local Oxide vehicle tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TireContactFrame {
    pub tick: u64,
    scrapes: [Option<CausalScrapeContact>; 4],
}

impl TireContactFrame {
    #[must_use]
    pub fn new(tick: u64, scrapes: [Option<CausalScrapeContact>; 4]) -> Self {
        Self {
            tick,
            scrapes: scrapes.map(|contact| contact.filter(CausalScrapeContact::is_excited)),
        }
    }

    #[must_use]
    pub fn scrapes(self) -> [Option<CausalScrapeContact>; 4] {
        self.scrapes
    }

    /// Project the same excitation used by the mixer to a bounded dual-motor
    /// command. This produces data for a platform consumer independently of PCM mute.
    #[must_use]
    pub fn rumble(self, pad: u32) -> RumbleEffect {
        let (mut weak, mut strong) = (0.0_f32, 0.0_f32);
        for contact in self.scrapes.into_iter().flatten() {
            let level = (5.0 * contact.gain).clamp(0.0, 1.0);
            let rough = unit(contact.material.roughness);
            let loose = unit(contact.material.looseness);
            let liquid = unit(contact.material.liquid_fraction);
            let wetness = unit(contact.material.wetness);
            // Dry asperities drive the higher band. Slush dampens that rasp
            // and shifts the same slip excitation toward the lower band.
            let rasp = (0.26 + 0.48 * rough + 0.26 * loose) * (1.0 - 0.82 * liquid);
            let churn = 0.16 + 0.66 * liquid + 0.18 * wetness;
            weak = weak.max(level * rasp);
            strong = strong.max(level * churn);
        }
        let duration_ms = if weak > 0.0 || strong > 0.0 {
            (SIM_DT * 1_000.0).ceil() as u32
        } else {
            0
        };
        RumbleEffect::new(pad, weak, strong, duration_ms)
    }
}

fn unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}
