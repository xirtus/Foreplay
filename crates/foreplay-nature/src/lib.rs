// SPDX-License-Identifier: MPL-2.0
//! Shared contracts for the **real nature** wave.
//!
//! Four parts are shared across every scene so no scene builds its own version:
//! 1. [`bite`] — Mass-conserving bites, soft Gaussian mouth sweeps for grass, tear phases, and
//!    intake ledgers.
//! 2. [`patch_water`] — Per-patch plant water balance, reversible drought droop/recovery/death,
//!    cut grass height, and dung return layered over [`foreplay_ground::GroundMap`] (never a
//!    second ground map).
//! 3. [`gut`] — Multi-chamber digestion, heat increment of feeding (HIF), dye-transit validation,
//!    and conserved dung return back to [`patch_water`].
//! 4. [`measure`] — Provenance-checked scene gates, Rushes feeding-head landmarks, held-back
//!    clip splits, footage-rights records, and the Eris feeding-spot queue handoff.
//!
//! Every published number carries [`Provenance::Measured`] with its source; every unmeasured
//! parameter carries [`Provenance::Guess`] with a plain-English reason so guesses stay visible
//! in every scene report.
//!
//! Units throughout: metres, seconds, kilograms, litres, watts, and normalized 0..1 fractions.

#![forbid(unsafe_code)]

pub mod bite;
pub mod gut;
pub mod measure;
pub mod patch_water;
pub mod provenance;

pub use bite::{
    BitePhase, BiteReceipt, BiteRequest, BiteTarget, FoodClass, MealLedger, MouthKernel, PreyKind,
};
pub use gut::{ChamberSpec, ExcretionEvent, GutSpec, GutState, MarkerPulse, ProvenanceReport};
pub use measure::{
    ClaimOutcome, ClipRecord, ClipRights, ClipSplit, FeedingHeadSpots, FeedingQueue, FeedingSlot,
    SceneGate, SceneId, all_scene_gates,
};
pub use patch_water::{PatchEnv, PatchField, PatchState, PlantHealth, RyegrassDroughtModel, SwardSample};
pub use provenance::{Provenance, Quantity};
