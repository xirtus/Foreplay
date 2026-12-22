// SPDX-License-Identifier: MPL-2.0

use std::f64::consts::TAU;

use crate::modal_graph::CausalScrapeContact;

/// A phase-coherent, Gaussian-windowed contact transient.
#[derive(Clone, Copy, Debug)]
pub struct CausalChirplet {
    center_s: f64,
    sigma_s: f64,
    frequency_hz: f64,
    sweep_hz_per_s: f64,
    amplitude: f64,
    sample_rate_hz: u32,
}

impl CausalChirplet {
    /// Fit a stock transient to a loaded contact. The render starts at `onset_s`.
    /// The contact's modal parameters and slip determine a bounded register and sweep.
    #[must_use]
    pub fn from_contact(
        onset_s: f64,
        contact: CausalScrapeContact,
        sample_rate_hz: u32,
    ) -> Option<Self> {
        let material = contact.material;
        if !contact.is_excited()
            || sample_rate_hz < 8_000
            || !onset_s.is_finite()
            || onset_s < 0.0
            || !material.reference_f0_hz.is_finite()
            || !material.q_damp.is_finite()
            || !material.wetness.is_finite()
        {
            return None;
        }
        let max_frequency = 0.45 * f64::from(sample_rate_hz);
        let sigma_s = 0.018 / (1.0 + f64::from(material.q_damp.clamp(0.0, 8.0)));
        let frequency_hz = (f64::from(material.reference_f0_hz)
            + f64::from(contact.slip_speed_mps.clamp(0.0, 18.0)) * 22.0)
            .clamp(50.0, 0.8 * max_frequency);
        let half_sweep_hz =
            (frequency_hz * 0.3 * f64::from(1.0 - 0.8 * material.wetness.clamp(0.0, 1.0)))
                .min(max_frequency - frequency_hz);
        Some(Self {
            center_s: onset_s + 4.0 * sigma_s,
            sigma_s,
            frequency_hz,
            sweep_hz_per_s: -half_sweep_hz / (4.0 * sigma_s),
            amplitude: 0.25 * f64::from(contact.gain.clamp(0.0, 1.0)),
            sample_rate_hz,
        })
    }

    /// Add the transient at absolute sample positions to an existing mono mix.
    /// Block boundaries leave its envelope and phase state consistent.
    pub fn add_to_mono(self, first_frame: u64, buffer: &mut [f32]) {
        for (index, sample) in buffer.iter_mut().enumerate() {
            let seconds =
                first_frame.saturating_add(index as u64) as f64 / f64::from(self.sample_rate_hz);
            let elapsed = seconds - self.center_s;
            let r = (elapsed / self.sigma_s).abs();
            if r >= 4.0 {
                continue;
            }
            let taper = (4.0 - r).min(1.0);
            let edge = taper * taper * (3.0 - 2.0 * taper);
            let phase = TAU * elapsed * (self.frequency_hz + 0.5 * self.sweep_hz_per_s * elapsed);
            let envelope = self.amplitude * (-0.5 * r * r).exp() * edge;
            *sample += (envelope * phase.sin()) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modal_graph::{AudioMaterialSurface, CausalScrapeMaterial};

    #[test]
    fn causal_chirplet_is_sample_aligned_block_stable_and_nyquist_bounded() {
        let material = CausalScrapeMaterial {
            surface: AudioMaterialSurface::Stone,
            card_id: 0,
            reference_f0_hz: 900.0,
            compaction: 0.3,
            temperature_c: 0.0,
            liquid_fraction: 0.0,
            wetness: 0.3,
            q_damp: 1.4,
            looseness: 0.2,
            crunch_grain_rate: 0.5,
            roughness: 0.1,
        };
        let mut contact = CausalScrapeContact {
            material,
            slip_speed_mps: 2.5,
            gain: 0.75,
        };
        let rate = 48_000;
        let chirplet = CausalChirplet::from_contact(0.25, contact, rate).unwrap();
        let mut mix = vec![0.0; 16_000];
        let mut split = mix.clone();
        chirplet.add_to_mono(0, &mut mix);
        for (index, block) in split.chunks_mut(113).enumerate() {
            chirplet.add_to_mono((index * 113) as u64, block);
        }
        assert_eq!(mix, split);
        assert!(mix[..12_000].iter().all(|&sample| sample == 0.0));
        assert!(mix[12_001..].iter().any(|sample| sample.abs() > 0.1));
        assert!(mix.iter().all(|sample| sample.abs() <= 0.25));
        let half_sweep = 4.0 * chirplet.sigma_s * chirplet.sweep_hz_per_s.abs();
        assert!(chirplet.frequency_hz + half_sweep <= 0.45 * f64::from(rate));
        assert!(chirplet.frequency_hz - half_sweep > 0.0);
        contact.slip_speed_mps = 0.0;
        assert!(CausalChirplet::from_contact(0.25, contact, rate).is_none());
    }
}
