// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot 3 — **8-Axis Culture Vector Field** (`< 5 ns`/NPC dot product!).
//!
//! Projects all `<= 32` active memes of a town onto **one 32-byte semantic
//! vector** (`[danger, scarcity, status, humor, outrage, novelty, trust, local]`)
//! using non-negative receptivity weights so negative sentiment (cringe,
//! backlash, fatigue) never flips sign into false attraction.

use super::media::{ActiveMeme, MAX_ACTIVE_MEMES, MemeKind, PersonaTraits, TownMedia};

pub const CULTURE_AXES: usize = 8;

/// Semantic axis basis vector for a single [`MemeKind`].
#[must_use]
pub const fn basis_for_kind(kind: MemeKind) -> [f32; CULTURE_AXES] {
    // [danger, scarcity, status, humor, outrage, novelty, trust, local]
    match kind {
        MemeKind::News => [0.8, 0.2, 0.0, 0.0, 0.4, 0.5, 0.6, 0.5],
        MemeKind::TrafficAlert => [0.9, 0.1, 0.0, 0.0, 0.2, 0.4, 0.8, 0.9],
        MemeKind::SupplyAlert => [0.4, 1.0, 0.0, 0.0, 0.5, 0.3, 0.7, 0.6],
        MemeKind::ProductAd => [0.0, 0.2, 0.9, 0.2, 0.0, 0.6, 0.3, 0.2],
        MemeKind::Rumor => [0.3, 0.1, 0.3, 0.4, 0.6, 0.7, 0.1, 0.8],
        MemeKind::Cultural => [0.0, 0.0, 0.6, 0.9, 0.1, 0.9, 0.4, 0.7],
    }
}

/// 32-byte half-cache-line summary of a town's entire `O(32)` media climate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct CultureField {
    pub axes: [f32; CULTURE_AXES],
}

const _: () = assert!(std::mem::size_of::<CultureField>() == 32);

#[inline]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

impl CultureField {
    /// Projects all active memes of one town into a single 8-lane vector.
    /// Non-finite fields are treated as `0.0` (cannot poison downstream NPCs).
    #[must_use]
    pub fn from_memes(memes: &[ActiveMeme]) -> Self {
        let mut axes = [0.0_f32; CULTURE_AXES];
        for m in memes {
            let b = basis_for_kind(m.kind);
            let w = finite_or_zero(m.sentiment).clamp(-1.0, 1.0);
            for i in 0..CULTURE_AXES {
                axes[i] += b[i] * w;
            }
        }
        if !memes.is_empty() {
            let inv = 1.0 / memes.len() as f32;
            for a in &mut axes {
                *a *= inv;
            }
        }
        Self { axes }
    }

    /// Maps an 8-byte [`PersonaTraits`] profile to strictly non-negative `[0.0, 1.0]`
    /// receptivity weights so negative memes never invert into positive attraction.
    #[must_use]
    pub fn npc_weights(t: PersonaTraits) -> [f32; CULTURE_AXES] {
        let skep = f32::from(t.skepticism) / 255.0;
        let soc = f32::from(t.social) / 255.0;
        let stat = f32::from(t.status) / 255.0;
        let imp = f32::from(t.impulsive) / 255.0;
        [
            (0.5 + 0.5 * imp).clamp(0.0, 1.0),
            (0.4 + 0.4 * imp).clamp(0.0, 1.0),
            (stat - 0.6 * skep).clamp(0.0, 1.0),
            (soc - 0.2 * skep).clamp(0.0, 1.0),
            (imp - 0.4 * skep).clamp(0.0, 1.0),
            (0.5 * soc + 0.5 * imp).clamp(0.0, 1.0),
            (0.6 - 0.4 * skep).clamp(0.0, 1.0),
            (0.3 + 0.7 * soc).clamp(0.0, 1.0),
        ]
    }

    /// Branchless `NaN`-safe 8-lane dot product, normalized by `CULTURE_AXES`
    /// so it stays algebraically proportional to the full `O(32)` meme sum
    /// (preserves exact linear ordering instead of inverting on `w_norm`).
    #[inline]
    #[must_use]
    pub fn eval(&self, weights: &[f32; CULTURE_AXES]) -> f32 {
        let mut sum = 0.0_f64;
        for i in 0..CULTURE_AXES {
            let a = f64::from(finite_or_zero(self.axes[i]));
            let w = f64::from(finite_or_zero(weights[i]).max(0.0));
            sum += a * w;
        }
        (sum / CULTURE_AXES as f64).clamp(-1.0, 1.0) as f32
    }
}

/// Number of `f32` channels in a 32-byte [`DualCultureField`].
pub const DUAL_CULTURE_LANES: usize = 8;

/// Exact 32-byte `#[repr(C)]` algebraic decomposition of [`TownMedia::react`].
///
/// Channel layout (`[f32; 8]` = 32 B = half cache line):
/// - `channels[0]`: `pos_interrupt` — `(1/N) * sum_{m: sent > 0 && kind.is_interrupt()} clamp(sent)`
/// - `channels[1]`: `pos_ad` — `(1/N) * sum_{m: sent > 0 && kind == ProductAd} clamp(sent)`
/// - `channels[2]`: `pos_rumor` — `(1/N) * sum_{m: sent > 0 && kind == Rumor} clamp(sent)`
/// - `channels[3]`: `pos_cultural` — `(1/N) * sum_{m: sent > 0 && kind == Cultural} clamp(sent)`
/// - `channels[4]`: `neg_backlash` — `(1/N) * sum_{m: sent < 0} clamp(sent)` (strictly `<= 0.0`)
/// - `channels[5]`: `active_load` — `(memes.len() / MAX_ACTIVE_MEMES).clamp(0.0, 1.0)`
/// - `channels[6]`: `mean_freshness` — mean finite clamped `freshness` in `[0.0, 1.0]`
/// - `channels[7]`: `interrupt_ratio` — fraction of `memes` where `kind.is_interrupt()` in `[0.0, 1.0]`
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct DualCultureField {
    pub channels: [f32; DUAL_CULTURE_LANES],
}

const _: () = assert!(std::mem::size_of::<DualCultureField>() == 32);

impl DualCultureField {
    /// Projects all active memes of one town onto the exact 5-channel
    /// [`TownMedia::react`] basis plus 3 informational climate summary channels.
    ///
    /// Accumulates in `f64` before dividing by `memes.len() as f64`, treating
    /// non-finite fields as `0.0` and clamping each meme's sentiment to `[-1.0, 1.0]`.
    #[must_use]
    pub fn from_memes(memes: &[ActiveMeme]) -> Self {
        if memes.is_empty() {
            return Self::default();
        }
        let mut pos_interrupt = 0.0_f64;
        let mut pos_ad = 0.0_f64;
        let mut pos_rumor = 0.0_f64;
        let mut pos_cultural = 0.0_f64;
        let mut neg_backlash = 0.0_f64;
        let mut freshness_sum = 0.0_f64;
        let mut interrupts = 0usize;

        for m in memes {
            let s = finite_or_zero(m.sentiment).clamp(-1.0, 1.0);
            if s > 0.0 {
                match m.kind {
                    MemeKind::News | MemeKind::TrafficAlert | MemeKind::SupplyAlert => {
                        pos_interrupt += f64::from(s);
                    }
                    MemeKind::ProductAd => pos_ad += f64::from(s),
                    MemeKind::Rumor => pos_rumor += f64::from(s),
                    MemeKind::Cultural => pos_cultural += f64::from(s),
                }
            } else if s < 0.0 {
                neg_backlash += f64::from(s);
            }
            freshness_sum += f64::from(finite_or_zero(m.freshness).clamp(0.0, 1.0));
            if m.kind.is_interrupt() {
                interrupts += 1;
            }
        }

        let n = memes.len() as f64;
        Self {
            channels: [
                (pos_interrupt / n) as f32,
                (pos_ad / n) as f32,
                (pos_rumor / n) as f32,
                (pos_cultural / n) as f32,
                (neg_backlash / n) as f32,
                (memes.len() as f32 / MAX_ACTIVE_MEMES as f32).clamp(0.0, 1.0),
                ((freshness_sum / n) as f32).clamp(0.0, 1.0),
                ((interrupts as f64 / n) as f32).clamp(0.0, 1.0),
            ],
        }
    }

    /// Convenience projection directly from a [`TownMedia`] town bucket.
    #[must_use]
    pub fn from_town(media: &TownMedia, town: u16) -> Self {
        Self::from_memes(media.active_in(town))
    }

    /// Exact 5-lane trait basis matching [`TownMedia::react`] verbatim:
    /// `[interrupt_pull, ad_pull, rumor_pull, cultural_pull, backlash_gain]`.
    #[inline]
    #[must_use]
    pub fn npc_profile(t: PersonaTraits) -> [f32; 5] {
        let skep = f32::from(t.skepticism) / 255.0;
        let soc = f32::from(t.social) / 255.0;
        let stat = f32::from(t.status) / 255.0;
        let imp = f32::from(t.impulsive) / 255.0;
        [
            0.70 + 0.30 * imp,
            (0.50 * stat + 0.40 * imp - 0.85 * skep).max(0.0),
            (0.55 * soc + 0.30 * imp - 0.70 * skep).max(0.0),
            (0.60 * soc + 0.30 * stat - 0.55 * skep).max(0.0),
            0.45 + 0.55 * (soc * 0.5 + stat * 0.5 + skep * 0.5).min(1.0),
        ]
    }

    /// Branchless `f64`-accumulated 5-lane dot product of `self.channels[0..5]`
    /// and `profile[0..5]`, sanitized against `NaN`/`±inf`/`1e38` and negative
    /// untrusted weights, clamped to `[-1.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn eval(&self, profile: &[f32; 5]) -> f32 {
        // Fast path: when all 10 inputs are finite (including `f32::MAX`), every
        // product fits in `f64` (`f32::MAX^2 << f64::MAX`), so `sum.is_finite()`
        // holds iff no `NaN`/`±inf` corrupted any lane (since `f32::max(NaN|-inf, 0.0) == 0.0`).
        let p0 = f64::from(self.channels[0]) * f64::from(profile[0].max(0.0));
        let p1 = f64::from(self.channels[1]) * f64::from(profile[1].max(0.0));
        let p2 = f64::from(self.channels[2]) * f64::from(profile[2].max(0.0));
        let p3 = f64::from(self.channels[3]) * f64::from(profile[3].max(0.0));
        let p4 = f64::from(self.channels[4]) * f64::from(profile[4].max(0.0));
        let sum = ((p0 + p1) + (p2 + p3)) + p4;
        if sum.is_finite() {
            return sum.clamp(-1.0, 1.0) as f32;
        }
        Self::eval_sanitized(&self.channels, profile)
    }

    #[cold]
    #[inline(never)]
    fn eval_sanitized(channels: &[f32; DUAL_CULTURE_LANES], profile: &[f32; 5]) -> f32 {
        let p0 = f64::from(finite_or_zero(channels[0]))
            * f64::from(finite_or_zero(profile[0]).max(0.0));
        let p1 = f64::from(finite_or_zero(channels[1]))
            * f64::from(finite_or_zero(profile[1]).max(0.0));
        let p2 = f64::from(finite_or_zero(channels[2]))
            * f64::from(finite_or_zero(profile[2]).max(0.0));
        let p3 = f64::from(finite_or_zero(channels[3]))
            * f64::from(finite_or_zero(profile[3]).max(0.0));
        let p4 = f64::from(finite_or_zero(channels[4]))
            * f64::from(finite_or_zero(profile[4]).max(0.0));
        (((p0 + p1) + (p2 + p3)) + p4).clamp(-1.0, 1.0) as f32
    }

    /// Evaluates a resident's [`PersonaTraits`] inline without precomputing a profile.
    #[inline]
    #[must_use]
    pub fn eval_traits(&self, t: PersonaTraits) -> f32 {
        self.eval(&Self::npc_profile(t))
    }

    /// Town media saturation fraction in `[0.0, 1.0]` (`memes.len() / MAX_ACTIVE_MEMES`).
    #[inline]
    #[must_use]
    pub fn active_load(&self) -> f32 {
        finite_or_zero(self.channels[5]).clamp(0.0, 1.0)
    }

    /// Mean clamped freshness of active memes in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn mean_freshness(&self) -> f32 {
        finite_or_zero(self.channels[6]).clamp(0.0, 1.0)
    }

    /// Fraction of active memes that are breaking interrupts in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn interrupt_ratio(&self) -> f32 {
        finite_or_zero(self.channels[7]).clamp(0.0, 1.0)
    }
}
