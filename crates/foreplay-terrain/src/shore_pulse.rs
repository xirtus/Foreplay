// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Shared water-contact pulses for the shoreline contact memory (review T8/A22).
//!
//! A waterfall, river outlet, drain or wave run-up does not get a second wet
//! map. It emits a typed, measured [`ShorePulse`] into the *same*
//! [`ShoreContactField`] film/pore layers and [`ShoreFoamField`] residue store
//! the shoreline already uses. This module is a consumer: it never solves or
//! edits water, and it never creates wetness without a volume source.
//!
//! # Ledger
//!
//! `volume_m3` is the source ledger for a pulse. [`accept_into`] clamps it to
//! [`SHORE_PULSE_MAX_VOLUME_M3`], spends part of it on a film increment
//! (shaped by `wetting_flux`, bounded by the receiver's film headroom), spends
//! the rest on pore filling up to the receiver's pore headroom, and derives
//! foam from `foam_mass` capped by the accepted volume. Unspent volume stays
//! with the source and is reported as `volume_unapplied_m3`; volume discarded
//! by the per-pulse cap is reported as `volume_clamped_m3`. Every accepted
//! receipt therefore satisfies
//!
//! ```text
//! volume_requested_m3 == volume_clamped_m3
//!                      + water_equivalent_accounted_m3
//!                      + volume_unapplied_m3
//! ```
//!
//! to floating-point precision (see [`ShorePulseReceipt::volume_closed`] and
//! the 0.5 % review gate). The conversions are explicit model constants:
//! one unit of film is [`SHORE_PULSE_FILM_EQUIVALENT_M`] of water depth over
//! the target cell, one unit of pore is [`SHORE_PULSE_PORE_EQUIVALENT_M`],
//! and a [`ShoreFoamField`] density of `1.0` is
//! [`SHORE_PULSE_FOAM_KG_PER_M2`] kg/m² of dry foam. `volume_m3` is the
//! authority; raising `wetting_flux` or `foam_mass` alone cannot create
//! wetness beyond what the volume (and for foam, the explicit yield cap) can
//! support.
//!
//! # Timing
//!
//! `valid_until_tick` is exclusive: a pulse is valid while `tick <
//! valid_until_tick`. `wetting_flux` is a film-per-second rate over
//! [`SHORE_PULSE_TICK_SECONDS`], the nominal exposure of one emitted pulse
//! slice. Emit one pulse per source per fixed simulation tick and advance
//! `revision` on each new emission. A tick older than `ShoreContactField::tick`
//! is rejected as stale. Expired, out-of-domain, non-finite, mismatched-support,
//! duplicate and saturated pulses return an all-zero contribution receipt and
//! do not mutate either field.
//!
//! [`ShorePulseJournal`] is an optional bounded idempotence ledger keyed by
//! `(source_id, revision)` that records accepted and rejected attempts. It is
//! serde-serialisable so a checkpoint can restore the same replay window.

use serde::{Deserialize, Serialize};

use crate::shore_contact::{ShoreContactField, ShoreFoamField, ShoreWetPulseDelta};

/// Per-pulse volume cap (m³). Any excess is reported in `volume_clamped_m3`.
pub const SHORE_PULSE_MAX_VOLUME_M3: f64 = 50.0;
/// Per-pulse wetting-flux cap (film-fraction per second).
pub const SHORE_PULSE_MAX_WETTING_FLUX: f32 = 120.0;
/// Per-pulse foam-mass cap (kg of dry residue).
pub const SHORE_PULSE_MAX_FOAM_MASS_KG: f32 = 40.0;
/// Nominal exposure of one pulse slice (seconds). One pulse slice is the
/// contribution accepted for a single fixed simulation tick.
pub const SHORE_PULSE_TICK_SECONDS: f32 = 1.0 / 60.0;
/// Water depth (m) represented by a film value of `1.0` on one target cell.
pub const SHORE_PULSE_FILM_EQUIVALENT_M: f32 = 0.005;
/// Water depth (m) represented by a pore value of `1.0` on one target cell.
pub const SHORE_PULSE_PORE_EQUIVALENT_M: f32 = 0.040;
/// Dry foam mass per square metre represented by a foam density of `1.0`.
pub const SHORE_PULSE_FOAM_KG_PER_M2: f32 = 1.0;
/// Hard upper bound on foam mass derived from one cubic metre of discharge.
pub const SHORE_PULSE_FOAM_YIELD_KG_PER_M3: f32 = 2.0;
/// Default replay window of [`ShorePulseJournal`] (entries, not bytes).
pub const SHORE_PULSE_JOURNAL_CAPACITY: usize = 16_384;
/// Largest capacity [`ShorePulseJournal::new`] will accept.
pub const SHORE_PULSE_JOURNAL_MAX_CAPACITY: usize = 262_144;

/// Where a measured pulse came from. This is provenance, not an authority:
/// every variant still has to pass the same volume-ledger gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShorePulseProvenance {
    /// Waterfall sheet hitting the plunge pool; `cascade` indexes the authored
    /// cascade layout.
    WaterfallImpact { cascade: u8 },
    /// Downstream runoff leaving a waterfall's pool.
    WaterfallRunoff { cascade: u8 },
    /// Surf-zone swash reaching the same shoreline support.
    ShorelineRunup,
    /// A river or creek outlet.
    RiverOutlet,
    /// A drain or other engineered outlet.
    Drain,
    /// Any other measured source that uses the same receiver contract.
    Other,
}

/// One measured water-contact contribution for one target cell.
///
/// See the module docs for the unit and timing contracts. `revision` is the
/// source's emission revision; with `source_id` it forms the idempotence key
/// used by [`ShorePulseJournal`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShorePulse {
    /// Non-zero identity of the emitting source (waterfall, outlet, ...).
    pub source_id: u64,
    /// Emission revision. Increase it for every new pulse slice from a source.
    pub revision: u32,
    /// Linear cell index in the shared [`ShoreContactField`] support.
    pub target_cell: u32,
    /// Source water volume for this pulse slice (m³). The only wetting ledger.
    pub volume_m3: f64,
    /// Requested film rate (film-fraction per second) over
    /// [`SHORE_PULSE_TICK_SECONDS`], capped by the volume ledger and receiver.
    pub wetting_flux: f32,
    /// Requested dry foam residue mass (kg), capped by the volume-derived
    /// yield and by the receiver.
    pub foam_mass: f32,
    /// Exclusive tick deadline: the pulse is valid while `tick < valid_until`.
    pub valid_until_tick: u32,
    pub provenance: ShorePulseProvenance,
}

/// Why a receiver refused a pulse. Every refusal has an all-zero contribution
/// receipt and leaves both fields untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShorePulseRejection {
    /// `source_id` was zero.
    InvalidSource,
    /// A numeric input was NaN or infinite.
    NonFinite,
    /// `volume_m3` was negative.
    NegativeVolume,
    /// There was no water volume to derive any contribution from.
    ZeroVolume,
    /// `wetting_flux` was negative.
    NegativeWettingFlux,
    /// `foam_mass` was negative.
    NegativeFoamMass,
    /// `tick` was older than the contact field's tick.
    StaleTick,
    /// `tick >= valid_until_tick`.
    Expired,
    /// The contact and foam fields do not describe the same grid.
    SupportMismatch,
    /// `target_cell` was outside the shared support.
    OutOfDomain,
    /// Every layer at the target cell was already at capacity.
    Saturated,
    /// The journal already saw this `(source_id, revision)` key.
    Duplicate,
}

/// Result of attempting to deliver one [`ShorePulse`].
///
/// A rejected receipt has `accepted == false`, a rejection reason and all
/// contribution/ledger amounts equal to zero (identifiers and `tick` are kept
/// for correlation). Accepted receipts close the volume ledger as documented
/// at module level. `film_added`/`pore_added` use the contact field's layer
/// units, `foam_added` uses the foam field's density units, and
/// `water_equivalent_accounted_m3` is the volume-equivalent actually added to
/// the film and pore layers.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShorePulseReceipt {
    pub source_id: u64,
    pub revision: u32,
    pub tick: u32,
    pub accepted: bool,
    pub rejection: Option<ShorePulseRejection>,
    pub film_added: f32,
    pub pore_added: f32,
    pub foam_added: f32,
    pub foam_mass_added_kg: f32,
    pub water_equivalent_accounted_m3: f64,
    pub volume_requested_m3: f64,
    pub volume_clamped_m3: f64,
    pub volume_unapplied_m3: f64,
    pub foam_mass_unapplied_kg: f32,
}

impl ShorePulseReceipt {
    /// True when no contribution or ledger amount was accepted.
    pub fn is_zero(&self) -> bool {
        !self.accepted
            && self.film_added == 0.0
            && self.pore_added == 0.0
            && self.foam_added == 0.0
            && self.foam_mass_added_kg == 0.0
            && self.water_equivalent_accounted_m3 == 0.0
            && self.volume_requested_m3 == 0.0
            && self.volume_clamped_m3 == 0.0
            && self.volume_unapplied_m3 == 0.0
            && self.foam_mass_unapplied_kg == 0.0
    }

    /// True when the requested volume splits exactly into the clamped,
    /// accounted and unapplied parts within the review's 0.5 % gate.
    pub fn volume_closed(&self) -> bool {
        if !self.accepted {
            return self.is_zero();
        }
        let parts =
            self.water_equivalent_accounted_m3 + self.volume_unapplied_m3 + self.volume_clamped_m3;
        parts.is_finite()
            && self.volume_requested_m3.is_finite()
            && (parts - self.volume_requested_m3).abs()
                <= self.volume_requested_m3.abs() * 0.005 + 1.0e-12
    }
}

fn zero_receipt(
    pulse: &ShorePulse,
    tick: u32,
    rejection: ShorePulseRejection,
) -> ShorePulseReceipt {
    ShorePulseReceipt {
        source_id: pulse.source_id,
        revision: pulse.revision,
        tick,
        accepted: false,
        rejection: Some(rejection),
        film_added: 0.0,
        pore_added: 0.0,
        foam_added: 0.0,
        foam_mass_added_kg: 0.0,
        water_equivalent_accounted_m3: 0.0,
        volume_requested_m3: 0.0,
        volume_clamped_m3: 0.0,
        volume_unapplied_m3: 0.0,
        foam_mass_unapplied_kg: 0.0,
    }
}

/// Deliver one measured pulse into the existing shared contact and foam fields.
///
/// The receiver validates every precondition before the first mutation, so a
/// rejection cannot leave partial state. `contact` and `foam` must describe
/// the same grid support. On acceptance the target cell receives a film/pore
/// increment via [`ShoreContactField::apply_wet_pulse`] and a bounded foam
/// residue increment via [`ShoreFoamField::apply_foam_pulse`]. Nothing else in
/// either field is written.
///
/// Validation order: source id, finiteness, negatives, zero volume, stale
/// tick, expiry, support match, target domain, then receiver capacity.
pub fn accept_into(
    contact: &mut ShoreContactField,
    foam: &mut ShoreFoamField,
    pulse: &ShorePulse,
    tick: u32,
) -> ShorePulseReceipt {
    if pulse.source_id == 0 {
        return zero_receipt(pulse, tick, ShorePulseRejection::InvalidSource);
    }
    if !pulse.volume_m3.is_finite()
        || !pulse.wetting_flux.is_finite()
        || !pulse.foam_mass.is_finite()
    {
        return zero_receipt(pulse, tick, ShorePulseRejection::NonFinite);
    }
    if pulse.volume_m3 < 0.0 {
        return zero_receipt(pulse, tick, ShorePulseRejection::NegativeVolume);
    }
    if pulse.wetting_flux < 0.0 {
        return zero_receipt(pulse, tick, ShorePulseRejection::NegativeWettingFlux);
    }
    if pulse.foam_mass < 0.0 {
        return zero_receipt(pulse, tick, ShorePulseRejection::NegativeFoamMass);
    }
    if pulse.volume_m3 == 0.0 {
        return zero_receipt(pulse, tick, ShorePulseRejection::ZeroVolume);
    }
    if tick < contact.tick() {
        return zero_receipt(pulse, tick, ShorePulseRejection::StaleTick);
    }
    if tick >= pulse.valid_until_tick {
        return zero_receipt(pulse, tick, ShorePulseRejection::Expired);
    }
    if contact.width() != foam.width() || contact.height() != foam.height() {
        return zero_receipt(pulse, tick, ShorePulseRejection::SupportMismatch);
    }
    let index = pulse.target_cell as usize;
    if index >= contact.cell_count() {
        return zero_receipt(pulse, tick, ShorePulseRejection::OutOfDomain);
    }

    // Bound the source inputs first; everything below is derived from these
    // bounded values and the receiver's own configuration.
    let volume_requested_m3 = pulse.volume_m3;
    let volume_m3 = volume_requested_m3.min(SHORE_PULSE_MAX_VOLUME_M3);
    let volume_clamped_m3 = volume_requested_m3 - volume_m3;
    let wetting_flux = pulse.wetting_flux.min(SHORE_PULSE_MAX_WETTING_FLUX);
    let foam_mass_requested_kg = pulse.foam_mass.min(SHORE_PULSE_MAX_FOAM_MASS_KG);

    let cell_size_m = contact.config().cell_size_m as f64;
    let area_m2 = cell_size_m * cell_size_m;
    let film_equivalent_m3 = area_m2 * f64::from(SHORE_PULSE_FILM_EQUIVALENT_M);
    let pore_equivalent_m3 = area_m2 * f64::from(SHORE_PULSE_PORE_EQUIVALENT_M);
    let film_headroom = (1.0 - contact.film()[index]).max(0.0) as f64;
    let pore_headroom = (1.0 - contact.pore()[index]).max(0.0) as f64;

    // Film: requested rate for one pulse exposure, bounded by film headroom
    // and by the volume that is actually available.
    let film_request = f64::from(wetting_flux) * f64::from(SHORE_PULSE_TICK_SECONDS);
    let film_delta = film_request
        .min(film_headroom)
        .min(volume_m3 / film_equivalent_m3) as f32;
    let film_volume_m3 = f64::from(film_delta) * film_equivalent_m3;

    // Pore: the residual volume fills pore headroom. Any amount that does not
    // fit is reported as unapplied volume, never silently discarded.
    let after_film_m3 = (volume_m3 - film_volume_m3).max(0.0);
    let pore_delta = (after_film_m3 / pore_equivalent_m3).min(pore_headroom) as f32;

    // Foam: requested dry mass capped by both the per-pulse cap and the
    // volume yield, then clamped by receiver headroom.
    let foam_budget_kg = f64::from(foam_mass_requested_kg)
        .min(volume_m3 * f64::from(SHORE_PULSE_FOAM_YIELD_KG_PER_M3));
    let foam_kg_per_density = area_m2 * f64::from(SHORE_PULSE_FOAM_KG_PER_M2);
    let foam_headroom = (foam.config().max_density - foam.density()[index]).max(0.0) as f64;
    let foam_delta = (foam_budget_kg / foam_kg_per_density).min(foam_headroom) as f32;

    if film_delta == 0.0 && pore_delta == 0.0 && foam_delta == 0.0 {
        return zero_receipt(pulse, tick, ShorePulseRejection::Saturated);
    }

    // Preconditions for both low-level calls have been validated above; they
    // can no longer fail, so the pair is applied without a transactional copy.
    let wet = if film_delta > 0.0 || pore_delta > 0.0 {
        contact
            .apply_wet_pulse(index, film_delta, pore_delta, tick)
            .expect("shore pulse prevalidated wet contribution")
    } else {
        ShoreWetPulseDelta::default()
    };
    let foam_added = if foam_delta > 0.0 {
        foam.apply_foam_pulse(index, foam_delta)
            .expect("shore pulse prevalidated foam contribution")
    } else {
        0.0
    };

    let water_equivalent_accounted_m3 = f64::from(wet.film_added) * film_equivalent_m3
        + f64::from(wet.pore_added) * pore_equivalent_m3;
    let volume_unapplied_m3 = (volume_m3 - water_equivalent_accounted_m3).max(0.0);
    let foam_mass_added_kg = f64::from(foam_added) * foam_kg_per_density;
    let foam_mass_unapplied_kg = (foam_budget_kg - foam_mass_added_kg).max(0.0) as f32;

    ShorePulseReceipt {
        source_id: pulse.source_id,
        revision: pulse.revision,
        tick,
        accepted: true,
        rejection: None,
        film_added: wet.film_added,
        pore_added: wet.pore_added,
        foam_added,
        foam_mass_added_kg: foam_mass_added_kg as f32,
        water_equivalent_accounted_m3,
        volume_requested_m3,
        volume_clamped_m3,
        volume_unapplied_m3,
        foam_mass_unapplied_kg,
    }
}

/// One recorded pulse attempt in a [`ShorePulseJournal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShorePulseJournalEntry {
    pub source_id: u64,
    pub revision: u32,
    /// Tick at which the attempt was delivered.
    pub tick: u32,
    pub accepted: bool,
    pub rejection: Option<ShorePulseRejection>,
}

/// Bounded idempotence ledger for pulse delivery.
///
/// Keys are `(source_id, revision)`: replaying the same pulse on the same tick
/// or after a save/restore returns a zero `Duplicate` receipt instead of
/// double-counting. A new emission from a source must advance `revision`.
/// Rejected attempts are recorded too, so replaying a rejected key is a
/// duplicate as well. Oldest entries are evicted once `capacity` is reached;
/// serialize the journal alongside the shoreline checkpoint to preserve the
/// replay window across a restart.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShorePulseJournal {
    capacity: usize,
    entries: Vec<ShorePulseJournalEntry>,
}

impl Default for ShorePulseJournal {
    fn default() -> Self {
        Self::new(SHORE_PULSE_JOURNAL_CAPACITY)
    }
}

impl ShorePulseJournal {
    /// Create a journal holding at most `capacity` entries (clamped to
    /// `1..=SHORE_PULSE_JOURNAL_MAX_CAPACITY`).
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.clamp(1, SHORE_PULSE_JOURNAL_MAX_CAPACITY),
            entries: Vec::new(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Recorded attempts in delivery order (oldest first).
    pub fn entries(&self) -> &[ShorePulseJournalEntry] {
        &self.entries
    }

    /// True when `(source_id, revision)` is already in the replay window.
    pub fn contains(&self, source_id: u64, revision: u32) -> bool {
        self.entries
            .iter()
            .any(|entry| entry.source_id == source_id && entry.revision == revision)
    }

    /// Deliver a pulse through [`accept_into`], refusing duplicate keys.
    ///
    /// A duplicate returns a zero `Duplicate` receipt without touching either
    /// field or adding another journal entry.
    pub fn apply(
        &mut self,
        contact: &mut ShoreContactField,
        foam: &mut ShoreFoamField,
        pulse: &ShorePulse,
        tick: u32,
    ) -> ShorePulseReceipt {
        if self.contains(pulse.source_id, pulse.revision) {
            return zero_receipt(pulse, tick, ShorePulseRejection::Duplicate);
        }
        let receipt = accept_into(contact, foam, pulse, tick);
        self.entries.push(ShorePulseJournalEntry {
            source_id: pulse.source_id,
            revision: pulse.revision,
            tick,
            accepted: receipt.accepted,
            rejection: receipt.rejection,
        });
        let capacity = self.capacity.max(1);
        if self.entries.len() > capacity {
            let excess = self.entries.len() - capacity;
            self.entries.drain(0..excess);
        }
        receipt
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shore_contact::{ShoreContactConfig, ShoreFoamConfig};

    const TICK: u32 = 100;
    const TARGET: u32 = 5;

    fn fields(width: usize, height: usize) -> (ShoreContactField, ShoreFoamField) {
        let mut config = ShoreContactConfig::default();
        config.width = width;
        config.height = height;
        let contact = ShoreContactField::new(config, &vec![0.0; width * height]).unwrap();
        let foam = ShoreFoamField::new(width, height, ShoreFoamConfig::default()).unwrap();
        (contact, foam)
    }

    fn pulse(target: u32, volume_m3: f64) -> ShorePulse {
        ShorePulse {
            source_id: 7,
            revision: 1,
            target_cell: target,
            volume_m3,
            wetting_flux: 12.0,
            foam_mass: 0.001,
            valid_until_tick: TICK + 5,
            provenance: ShorePulseProvenance::Other,
        }
    }

    fn assert_zero(receipt: &ShorePulseReceipt, expected: ShorePulseRejection) {
        assert!(!receipt.accepted);
        assert_eq!(receipt.rejection, Some(expected));
        assert!(receipt.is_zero(), "{receipt:?}");
        assert_eq!(receipt.film_added, 0.0);
        assert_eq!(receipt.pore_added, 0.0);
        assert_eq!(receipt.foam_added, 0.0);
        assert_eq!(receipt.foam_mass_added_kg, 0.0);
        assert_eq!(receipt.water_equivalent_accounted_m3, 0.0);
        assert_eq!(receipt.volume_requested_m3, 0.0);
        assert_eq!(receipt.volume_clamped_m3, 0.0);
        assert_eq!(receipt.volume_unapplied_m3, 0.0);
        assert_eq!(receipt.foam_mass_unapplied_kg, 0.0);
    }

    #[test]
    fn zero_volume_pulse_adds_no_wetness_or_foam() {
        let (mut contact, mut foam) = fields(4, 3);
        let contact_hash = contact.state_hash();
        let foam_hash = foam.state_hash();
        let mut p = pulse(TARGET, 0.0);
        p.wetting_flux = SHORE_PULSE_MAX_WETTING_FLUX;
        p.foam_mass = SHORE_PULSE_MAX_FOAM_MASS_KG;

        let receipt = accept_into(&mut contact, &mut foam, &p, TICK);
        assert_zero(&receipt, ShorePulseRejection::ZeroVolume);
        assert_eq!(receipt.source_id, p.source_id);
        assert_eq!(receipt.revision, p.revision);
        assert_eq!(receipt.tick, TICK);
        assert_eq!(contact.state_hash(), contact_hash);
        assert_eq!(foam.state_hash(), foam_hash);
        assert!(contact.film().iter().all(|&value| value == 0.0));
        assert!(contact.pore().iter().all(|&value| value == 0.0));
        assert!(foam.density().iter().all(|&value| value == 0.0));
    }

    #[test]
    fn one_pulse_wets_only_its_target_with_film_pore_and_foam() {
        let (mut contact, mut foam) = fields(4, 3);
        let p = pulse(TARGET, 0.002);
        let receipt = accept_into(&mut contact, &mut foam, &p, TICK);

        assert!(receipt.accepted, "{receipt:?}");
        assert_eq!(receipt.rejection, None);
        assert!(receipt.film_added > 0.0 && receipt.film_added <= 1.0);
        assert!(receipt.pore_added > 0.0 && receipt.pore_added <= 1.0);
        assert!(receipt.foam_added > 0.0);
        assert!(receipt.foam_mass_added_kg > 0.0);
        assert!(receipt.water_equivalent_accounted_m3 > 0.0);
        assert!(receipt.volume_closed(), "{receipt:?}");
        assert_eq!(contact.film()[TARGET as usize], receipt.film_added);
        assert_eq!(contact.pore()[TARGET as usize], receipt.pore_added);
        assert_eq!(foam.density()[TARGET as usize], receipt.foam_added);
        assert_eq!(foam.is_stranded()[TARGET as usize], 1);
        assert_eq!(contact.tick(), TICK);
        for index in 0..contact.cell_count() {
            if index != TARGET as usize {
                assert_eq!(contact.film()[index], 0.0, "film at {index}");
                assert_eq!(contact.pore()[index], 0.0, "pore at {index}");
                assert_eq!(foam.density()[index], 0.0, "foam at {index}");
            }
        }

        // Deterministic: an identical untouched receiver produces the exact
        // same receipt and state.
        let (mut contact_again, mut foam_again) = fields(4, 3);
        let again = accept_into(&mut contact_again, &mut foam_again, &p, TICK);
        assert_eq!(again, receipt);
        assert_eq!(contact.state_hash(), contact_again.state_hash());
        assert_eq!(foam.state_hash(), foam_again.state_hash());

        // Typed data survives serde round-trips without changing any bits.
        let pulse_json = serde_json::to_vec(&p).unwrap();
        assert_eq!(
            serde_json::from_slice::<ShorePulse>(&pulse_json).unwrap(),
            p
        );
        let receipt_json = serde_json::to_vec(&receipt).unwrap();
        assert_eq!(
            serde_json::from_slice::<ShorePulseReceipt>(&receipt_json).unwrap(),
            receipt
        );
        assert_eq!(
            serde_json::from_slice::<ShorePulseProvenance>(
                &serde_json::to_vec(&ShorePulseProvenance::WaterfallImpact { cascade: 2 }).unwrap()
            )
            .unwrap(),
            ShorePulseProvenance::WaterfallImpact { cascade: 2 }
        );
    }

    #[test]
    fn invalid_expired_stale_and_out_of_domain_pulses_do_not_mutate() {
        let (mut base_contact, mut base_foam) = fields(4, 3);
        base_contact.apply_wet_pulse(0, 0.01, 0.01, 10).unwrap();
        base_foam.apply_foam_pulse(0, 0.01).unwrap();
        assert_eq!(base_contact.tick(), 10);

        let cases: Vec<(&str, ShorePulse, ShorePulseRejection)> = vec![
            (
                "zero source id",
                ShorePulse {
                    source_id: 0,
                    ..pulse(TARGET, 0.002)
                },
                ShorePulseRejection::InvalidSource,
            ),
            (
                "NaN volume",
                ShorePulse {
                    volume_m3: f64::NAN,
                    ..pulse(TARGET, 0.002)
                },
                ShorePulseRejection::NonFinite,
            ),
            (
                "infinite flux",
                ShorePulse {
                    wetting_flux: f32::INFINITY,
                    ..pulse(TARGET, 0.002)
                },
                ShorePulseRejection::NonFinite,
            ),
            (
                "NaN foam",
                ShorePulse {
                    foam_mass: f32::NAN,
                    ..pulse(TARGET, 0.002)
                },
                ShorePulseRejection::NonFinite,
            ),
            (
                "negative volume",
                pulse(TARGET, -1.0),
                ShorePulseRejection::NegativeVolume,
            ),
            (
                "negative flux",
                ShorePulse {
                    wetting_flux: -1.0,
                    ..pulse(TARGET, 0.002)
                },
                ShorePulseRejection::NegativeWettingFlux,
            ),
            (
                "negative foam",
                ShorePulse {
                    foam_mass: -1.0,
                    ..pulse(TARGET, 0.002)
                },
                ShorePulseRejection::NegativeFoamMass,
            ),
            (
                "expired exactly at deadline",
                ShorePulse {
                    valid_until_tick: 10,
                    ..pulse(TARGET, 0.002)
                },
                ShorePulseRejection::Expired,
            ),
            (
                "expired before deadline",
                ShorePulse {
                    valid_until_tick: 5,
                    ..pulse(TARGET, 0.002)
                },
                ShorePulseRejection::Expired,
            ),
            (
                "out of domain",
                pulse(4 * 3, 0.002),
                ShorePulseRejection::OutOfDomain,
            ),
            (
                "stale tick",
                ShorePulse {
                    valid_until_tick: 100,
                    ..pulse(TARGET, 0.002)
                },
                ShorePulseRejection::StaleTick,
            ),
        ];

        for (label, case, expected) in cases {
            let (mut contact, mut foam) = (base_contact.clone(), base_foam.clone());
            let contact_hash = contact.state_hash();
            let foam_hash = foam.state_hash();
            let tick = if label == "stale tick" { 9 } else { 10 };
            let receipt = accept_into(&mut contact, &mut foam, &case, tick);
            assert_zero(&receipt, expected);
            assert_eq!(contact.state_hash(), contact_hash, "{label}");
            assert_eq!(foam.state_hash(), foam_hash, "{label}");
        }

        // The two receivers must describe the same support.
        let (mut contact, _) = (base_contact.clone(), base_foam.clone());
        let mut mismatched = ShoreFoamField::new(4, 2, ShoreFoamConfig::default()).unwrap();
        let contact_hash = contact.state_hash();
        let foam_hash = mismatched.state_hash();
        let receipt = accept_into(&mut contact, &mut mismatched, &pulse(TARGET, 0.002), 10);
        assert_zero(&receipt, ShorePulseRejection::SupportMismatch);
        assert_eq!(contact.state_hash(), contact_hash);
        assert_eq!(mismatched.state_hash(), foam_hash);
    }

    #[test]
    fn inputs_clamp_and_a_full_receiver_refuses_without_mutation() {
        // Excess flux is clamped to the declared cap: huge and capped flux
        // produce exactly the same state and receipt.
        let (mut contact_a, mut foam_a) = fields(4, 3);
        let (mut contact_b, mut foam_b) = fields(4, 3);
        let mut huge_flux = pulse(TARGET, 0.0008);
        huge_flux.wetting_flux = 1.0e9;
        let mut capped_flux = huge_flux;
        capped_flux.wetting_flux = SHORE_PULSE_MAX_WETTING_FLUX;
        let receipt_a = accept_into(&mut contact_a, &mut foam_a, &huge_flux, TICK);
        let receipt_b = accept_into(&mut contact_b, &mut foam_b, &capped_flux, TICK);
        assert!(receipt_a.accepted);
        assert_eq!(receipt_a, receipt_b);
        assert_eq!(contact_a.state_hash(), contact_b.state_hash());
        assert_eq!(foam_a.state_hash(), foam_b.state_hash());

        // A huge pulse fills the target; the requested volume beyond the cap
        // and beyond cell capacity is reported, never silently added.
        let (mut contact, mut foam) = fields(4, 3);
        let mut large = pulse(TARGET, 1_000.0);
        large.wetting_flux = 1.0e9;
        large.foam_mass = 1.0e9;
        large.valid_until_tick = 1_000;
        let receipt = accept_into(&mut contact, &mut foam, &large, TICK);
        assert!(receipt.accepted, "{receipt:?}");
        assert_eq!(receipt.volume_requested_m3, 1_000.0);
        assert_eq!(
            receipt.volume_clamped_m3,
            1_000.0 - SHORE_PULSE_MAX_VOLUME_M3
        );
        assert!(receipt.volume_unapplied_m3 > 0.0);
        assert!(receipt.volume_closed(), "{receipt:?}");
        assert_eq!(contact.film()[TARGET as usize], 1.0);
        assert_eq!(contact.pore()[TARGET as usize], 1.0);
        assert!(receipt.film_added <= 1.0);
        assert!(receipt.pore_added <= 1.0);
        assert!(foam.density()[TARGET as usize] <= foam.config().max_density);
        assert!(receipt.foam_mass_added_kg <= SHORE_PULSE_MAX_FOAM_MASS_KG);
        let foam_budget_kg = SHORE_PULSE_MAX_FOAM_MASS_KG
            .min(SHORE_PULSE_MAX_VOLUME_M3 as f32 * SHORE_PULSE_FOAM_YIELD_KG_PER_M3);
        assert!(
            (receipt.foam_mass_added_kg + receipt.foam_mass_unapplied_kg - foam_budget_kg).abs()
                < 1.0e-3
        );

        // The receiver is now full: another pulse must be refused with a zero
        // receipt and no state change.
        let contact_hash = contact.state_hash();
        let foam_hash = foam.state_hash();
        let mut second = pulse(TARGET, 0.002);
        second.revision = 2;
        second.valid_until_tick = 1_000;
        let refused = accept_into(&mut contact, &mut foam, &second, TICK);
        assert_zero(&refused, ShorePulseRejection::Saturated);
        assert_eq!(contact.state_hash(), contact_hash);
        assert_eq!(foam.state_hash(), foam_hash);
    }

    #[test]
    fn wetting_ledger_closes_within_half_a_percent() {
        let volumes = [
            1.0e-7, 1.0e-5, 8.0e-4, 2.0e-3, 7.2e-3, 0.02, 1.0, 50.0, 123.4,
        ];
        let fluxes = [0.0, 1.0, 12.0, 60.0, SHORE_PULSE_MAX_WETTING_FLUX, 1.0e9];
        let area_m2 = 0.4_f64 * 0.4_f64;
        let mut counted = 0;

        for &volume in &volumes {
            for &flux in &fluxes {
                let (mut contact, mut foam) = fields(4, 3);
                let mut p = pulse(TARGET, volume);
                p.wetting_flux = flux;
                p.foam_mass = 0.25;
                let receipt = accept_into(&mut contact, &mut foam, &p, TICK);
                assert!(receipt.accepted, "volume={volume} flux={flux}: {receipt:?}");
                assert!(
                    receipt.volume_closed(),
                    "volume={volume} flux={flux}: {receipt:?}"
                );

                let parts = receipt.water_equivalent_accounted_m3
                    + receipt.volume_unapplied_m3
                    + receipt.volume_clamped_m3;
                let tolerance = receipt.volume_requested_m3 * 0.005 + 1.0e-12;
                assert!(
                    (parts - receipt.volume_requested_m3).abs() <= tolerance,
                    "volume={volume} flux={flux}: {parts} vs {}",
                    receipt.volume_requested_m3
                );
                assert!(receipt.film_added >= 0.0 && receipt.film_added <= 1.0);
                assert!(receipt.pore_added >= 0.0 && receipt.pore_added <= 1.0);
                assert!(receipt.water_equivalent_accounted_m3 >= 0.0);

                // The receipt's accounted volume is exactly what the field
                // retained, re-derived from the actual layer deltas.
                let recomputed = f64::from(receipt.film_added)
                    * area_m2
                    * f64::from(SHORE_PULSE_FILM_EQUIVALENT_M)
                    + f64::from(receipt.pore_added)
                        * area_m2
                        * f64::from(SHORE_PULSE_PORE_EQUIVALENT_M);
                assert!(
                    (recomputed - receipt.water_equivalent_accounted_m3).abs()
                        <= 1.0e-12 + recomputed * 1.0e-6
                );
                assert_eq!(contact.film()[TARGET as usize], receipt.film_added);
                assert_eq!(contact.pore()[TARGET as usize], receipt.pore_added);
                assert!(receipt.water_equivalent_accounted_m3 <= volume * 1.005);
                counted += 1;
            }
        }
        assert_eq!(counted, volumes.len() * fluxes.len());
    }

    #[test]
    fn journal_deduplicates_replay_and_survives_serde() {
        let (mut contact, mut foam) = fields(4, 3);
        let mut journal = ShorePulseJournal::new(8);
        let mut p = pulse(TARGET, 1.0e-5);
        p.wetting_flux = 1.0;
        p.foam_mass = 0.0;

        let first = journal.apply(&mut contact, &mut foam, &p, TICK);
        assert!(first.accepted, "{first:?}");
        assert_eq!(journal.len(), 1);
        assert!(journal.contains(p.source_id, p.revision));

        let contact_hash = contact.state_hash();
        let foam_hash = foam.state_hash();
        let duplicate = journal.apply(&mut contact, &mut foam, &p, TICK);
        assert_zero(&duplicate, ShorePulseRejection::Duplicate);
        assert_eq!(contact.state_hash(), contact_hash);
        assert_eq!(foam.state_hash(), foam_hash);
        assert_eq!(journal.len(), 1);

        // A new emission from the same source needs only a new revision.
        let mut next = p;
        next.revision = 2;
        let accepted_next = journal.apply(&mut contact, &mut foam, &next, TICK);
        assert!(accepted_next.accepted, "{accepted_next:?}");
        assert_eq!(journal.len(), 2);

        // Rejected attempts are recorded too, so replaying one is a duplicate.
        let mut bad = p;
        bad.revision = 99;
        bad.target_cell = 4 * 3;
        let rejected = journal.apply(&mut contact, &mut foam, &bad, TICK);
        assert_zero(&rejected, ShorePulseRejection::OutOfDomain);
        assert_eq!(journal.len(), 3);
        let replay = journal.apply(&mut contact, &mut foam, &bad, TICK);
        assert_zero(&replay, ShorePulseRejection::Duplicate);
        assert_eq!(journal.len(), 3);
        assert!(!journal.entries()[2].accepted);
        assert_eq!(journal.entries()[2].revision, 99);

        // Serde round-trip keeps the same replay window and ordering.
        let bytes = serde_json::to_vec(&journal).unwrap();
        let restored: ShorePulseJournal = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(restored, journal);
        assert!(restored.contains(p.source_id, p.revision));

        // Capacity is bounded and evicts the oldest entries.
        let mut bounded = ShorePulseJournal::new(2);
        for revision in 10..13 {
            let mut q = p;
            q.revision = revision;
            q.target_cell = 0;
            let _ = bounded.apply(&mut contact, &mut foam, &q, TICK);
        }
        assert_eq!(bounded.len(), 2);
        assert!(!bounded.contains(p.source_id, 10));
        assert!(bounded.contains(p.source_id, 12));
        assert_eq!(
            ShorePulseJournal::default().capacity(),
            SHORE_PULSE_JOURNAL_CAPACITY
        );
    }
}
