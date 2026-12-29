// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot 3 — **8-Axis Culture Vector Field** (`< 5 ns`/NPC dot product!).
//!
//! Projects all `<= 32` active memes of a town onto **one 32-byte semantic
//! vector** (`[danger, scarcity, status, humor, outrage, novelty, trust, local]`)
//! using non-negative receptivity weights so negative sentiment (cringe,
//! backlash, fatigue) never flips sign into false attraction.

use super::media::{ActiveMeme, MemeKind, PersonaTraits};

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
