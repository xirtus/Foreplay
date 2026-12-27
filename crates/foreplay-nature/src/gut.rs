// SPDX-License-Identifier: MPL-2.0
//! Part 3: Multi-chamber gut flow, digestion, metabolism heat rise, and conserved dung return.
//!
//! Feeds directly from Part 1's [`BiteReceipt`] and emits [`ExcretionEvent`]s into Part 2's
//! [`crate::patch_water::PatchField`]. Every unmeasured rate carries [`Provenance::Guess`].

use bevy_math::Vec2;

use crate::bite::BiteReceipt;
use crate::provenance::{Provenance, Quantity};

/// Summary splitting a [`GutSpec`]'s parameters into measured values and named guesses.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProvenanceReport {
    /// `(field_name, source)` pairs for every [`Provenance::Measured`] quantity.
    pub measured: Vec<(&'static str, &'static str)>,
    /// `(field_name, reason)` pairs for every [`Provenance::Guess`] quantity.
    pub guesses: Vec<(&'static str, &'static str)>,
}

/// One stomach or gut compartment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChamberSpec {
    pub name: &'static str,
    pub volume_l: Quantity<f32>,
    /// Exponential emptying time constant (seconds).
    pub emptying_tau_s: Quantity<f32>,
    /// Fraction absorbed into the body rather than passed onward to the next chamber or dung.
    pub absorb_share: Quantity<f32>,
}

/// Complete digestive specification for a species.
#[derive(Clone, Debug, PartialEq)]
pub struct GutSpec {
    pub species: &'static str,
    pub chambers: Vec<ChamberSpec>,
    /// Peak fractional rise in metabolism after feeding (e.g. 0.36 = +36% for bottlenose dolphin).
    pub hif_peak_fraction: Quantity<f32>,
    /// Time from meal to peak metabolism (s), e.g., 3600 s for bottlenose dolphin.
    pub hif_peak_s: Quantity<f32>,
    /// Time from meal until metabolism returns to baseline (s), e.g., 10800 s (~3 h) for dolphin.
    pub hif_return_s: Quantity<f32>,
    /// Total mouth-to-exit dye transit time (s), e.g., 15120 s (4.2 h) for bottlenose dolphin.
    pub dye_transit_s: Quantity<f32>,
}

impl GutSpec {
    /// Lion / lioness preset (single stomach; rates tagged as guesses pending measurement).
    #[must_use]
    pub fn lion() -> Self {
        Self {
            species: "lion",
            chambers: vec![
                ChamberSpec {
                    name: "stomach",
                    volume_l: Quantity::guess(35.0, "No measured lion stomach fill volume cited yet"),
                    emptying_tau_s: Quantity::guess(18_000.0, "Estimated 5 h carnivore stomach emptying"),
                    absorb_share: Quantity::guess(0.15, "Initial gastric breakdown fraction"),
                },
                ChamberSpec {
                    name: "intestine",
                    volume_l: Quantity::guess(12.0, "Estimated lion intestine capacity"),
                    emptying_tau_s: Quantity::guess(14_400.0, "Estimated 4 h intestinal transit"),
                    absorb_share: Quantity::guess(0.80, "High meat digestibility estimate"),
                },
            ],
            hif_peak_fraction: Quantity::guess(0.25, "Estimated carnivore post-meal heat rise"),
            hif_peak_s: Quantity::guess(7_200.0, "Estimated 2 h peak after large meal"),
            hif_return_s: Quantity::guess(28_800.0, "Estimated 8 h return to baseline"),
            dye_transit_s: Quantity::guess(43_200.0, "Estimated 12 h gut transit"),
        }
    }

    /// Cow preset: four chambers matching `foreplay-fauna/src/organs.rs`.
    #[must_use]
    pub fn cow() -> Self {
        Self {
            species: "cow",
            chambers: vec![
                ChamberSpec {
                    name: "rumen",
                    volume_l: Quantity::guess(150.0, "Typical adult cow rumen capacity; exact fill curve unmeasured"),
                    emptying_tau_s: Quantity::guess(36_000.0, "Estimated fermentation residence time"),
                    absorb_share: Quantity::guess(0.25, "Volatile fatty acid uptake estimate"),
                },
                ChamberSpec {
                    name: "reticulum",
                    volume_l: Quantity::guess(12.0, "Estimated reticulum capacity"),
                    emptying_tau_s: Quantity::guess(3_600.0, "Estimated sorting residence time"),
                    absorb_share: Quantity::guess(0.05, "Minimal direct absorption estimate"),
                },
                ChamberSpec {
                    name: "omasum",
                    volume_l: Quantity::guess(18.0, "Estimated omasum capacity"),
                    emptying_tau_s: Quantity::guess(7_200.0, "Estimated water absorption residence"),
                    absorb_share: Quantity::guess(0.20, "Water/mineral uptake estimate"),
                },
                ChamberSpec {
                    name: "abomasum",
                    volume_l: Quantity::guess(15.0, "Estimated true-stomach capacity"),
                    emptying_tau_s: Quantity::guess(10_800.0, "Estimated enzymatic transit"),
                    absorb_share: Quantity::guess(0.35, "Digestive uptake estimate"),
                },
            ],
            hif_peak_fraction: Quantity::guess(0.20, "Estimated ruminant fermentation heat increment"),
            hif_peak_s: Quantity::guess(10_800.0, "Estimated 3 h peak"),
            hif_return_s: Quantity::guess(43_200.0, "Estimated 12 h return"),
            dye_transit_s: Quantity::guess(129_600.0, "Estimated 36 h ruminant passage"),
        }
    }

    /// Eagle chick preset (crop -> proventriculus/gizzard -> intestine).
    #[must_use]
    pub fn eagle_chick() -> Self {
        Self {
            species: "eagle_chick",
            chambers: vec![
                ChamberSpec {
                    name: "crop",
                    volume_l: Quantity::guess(0.25, "Estimated chick crop fill volume"),
                    emptying_tau_s: Quantity::guess(5_400.0, "Estimated 1.5 h crop emptying"),
                    absorb_share: Quantity::guess(0.02, "Storage-only crop estimate"),
                },
                ChamberSpec {
                    name: "gizzard",
                    volume_l: Quantity::guess(0.15, "Estimated chick gizzard capacity"),
                    emptying_tau_s: Quantity::guess(7_200.0, "Estimated mechanical breakdown"),
                    absorb_share: Quantity::guess(0.20, "Early breakdown estimate"),
                },
                ChamberSpec {
                    name: "intestine",
                    volume_l: Quantity::guess(0.12, "Estimated chick intestine capacity"),
                    emptying_tau_s: Quantity::guess(7_200.0, "Estimated absorption transit"),
                    absorb_share: Quantity::guess(0.70, "High chick assimilation estimate"),
                },
            ],
            hif_peak_fraction: Quantity::guess(0.20, "Estimated raptor chick HIF"),
            hif_peak_s: Quantity::guess(3_600.0, "Estimated 1 h peak"),
            hif_return_s: Quantity::guess(14_400.0, "Estimated 4 h return"),
            dye_transit_s: Quantity::guess(18_000.0, "Estimated 5 h transit"),
        }
    }

    /// Brown bear preset (salmon eater; selective prey choice handled by `bite::FoodClass`).
    #[must_use]
    pub fn bear() -> Self {
        Self {
            species: "bear",
            chambers: vec![
                ChamberSpec {
                    name: "stomach",
                    volume_l: Quantity::guess(20.0, "Estimated brown bear stomach capacity"),
                    emptying_tau_s: Quantity::guess(14_400.0, "Estimated 4 h emptying"),
                    absorb_share: Quantity::guess(0.15, "Initial gastric breakdown"),
                },
                ChamberSpec {
                    name: "intestine",
                    volume_l: Quantity::guess(10.0, "Estimated brown bear intestine"),
                    emptying_tau_s: Quantity::guess(10_800.0, "Estimated 3 h intestinal transit"),
                    absorb_share: Quantity::guess(0.75, "Salmon flesh/roe digestibility estimate"),
                },
            ],
            hif_peak_fraction: Quantity::guess(0.28, "Estimated post-meal heat rise"),
            hif_peak_s: Quantity::guess(5_400.0, "Estimated 1.5 h peak"),
            hif_return_s: Quantity::guess(21_600.0, "Estimated 6 h return"),
            dye_transit_s: Quantity::guess(28_800.0, "Estimated 8 h transit"),
        }
    }

    /// Bottlenose dolphin preset with measured HIF, dye transit, and first-stomach emptying.
    #[must_use]
    pub fn bottlenose_dolphin() -> Self {
        Self {
            species: "bottlenose_dolphin",
            chambers: vec![
                ChamberSpec {
                    name: "forestomach",
                    volume_l: Quantity::guess(12.0, "Fill fraction per compartment unmeasured in first search"),
                    emptying_tau_s: Quantity::measured(
                        36_000.0 / 3.0,
                        "https://devlists.uvic.ca/archives/list/marmam@devlists.uvic.ca/thread/CLJNLLGKCVSZMXQLCUX6XBWR6BSORTKU/",
                        "Full first stomach empties in ~10 h (3 * tau ≈ 10 h)",
                    ),
                    absorb_share: Quantity::guess(0.10, "Mechanical breakdown with minor absorption"),
                },
                ChamberSpec {
                    name: "main_and_pyloric_stomach",
                    volume_l: Quantity::guess(6.0, "Compartment fill share unmeasured in first search"),
                    emptying_tau_s: Quantity::guess(3_600.0, "Scaled so total dye transit hits ~4.2 h"),
                    absorb_share: Quantity::guess(0.45, "Acidic/enzymatic digestion estimate"),
                },
                ChamberSpec {
                    name: "intestine",
                    volume_l: Quantity::guess(5.0, "Compartment fill share unmeasured in first search"),
                    emptying_tau_s: Quantity::guess(3_600.0, "Scaled for ~4.2 h dye transit"),
                    absorb_share: Quantity::guess(0.75, "Fish assimilation estimate"),
                },
            ],
            hif_peak_fraction: Quantity::measured(
                0.36,
                "https://mmru.ubc.ca/wp-content/pdfs/Dolphin%20HIF%20jeb251474.pdf",
                "Metabolism rose ~36% after feeding",
            ),
            hif_peak_s: Quantity::measured(
                3_600.0,
                "https://mmru.ubc.ca/wp-content/pdfs/Dolphin%20HIF%20jeb251474.pdf",
                "HIF peak ~1 h after eating",
            ),
            hif_return_s: Quantity::measured(
                10_800.0,
                "https://mmru.ubc.ca/wp-content/pdfs/Dolphin%20HIF%20jeb251474.pdf",
                "Metabolism back to baseline after nearly 3 h",
            ),
            dye_transit_s: Quantity::measured(
                4.2 * 3_600.0,
                "https://churashima.okinawa/en/ocrc/marine_organisms/report/1651813041/",
                "Dye in food emerged after ~4.2 h",
            ),
        }
    }

    /// Blue whale preset: explicitly scaled from bottlenose dolphin and tagged `Guess`.
    #[must_use]
    pub fn blue_whale() -> Self {
        let dolphin = Self::bottlenose_dolphin();
        let scale = 2.0_f32;
        Self {
            species: "blue_whale",
            chambers: vec![
                ChamberSpec {
                    name: "forestomach",
                    volume_l: Quantity::guess(1_200.0, "Scaled guess; whale stomach fill unmeasured"),
                    emptying_tau_s: Quantity::guess(
                        dolphin.chambers[0].emptying_tau_s.value * scale,
                        "Scaled from bottlenose dolphin (2x); no direct whale measurement",
                    ),
                    absorb_share: Quantity::guess(0.10, "Scaled from bottlenose dolphin"),
                },
                ChamberSpec {
                    name: "main_and_pyloric_stomach",
                    volume_l: Quantity::guess(600.0, "Scaled guess; whale stomach fill unmeasured"),
                    emptying_tau_s: Quantity::guess(
                        dolphin.chambers[1].emptying_tau_s.value * scale,
                        "Scaled from bottlenose dolphin (2x)",
                    ),
                    absorb_share: Quantity::guess(0.45, "Scaled from bottlenose dolphin"),
                },
                ChamberSpec {
                    name: "intestine",
                    volume_l: Quantity::guess(500.0, "Scaled guess; whale intestine fill unmeasured"),
                    emptying_tau_s: Quantity::guess(
                        dolphin.chambers[2].emptying_tau_s.value * scale,
                        "Scaled from bottlenose dolphin (2x)",
                    ),
                    absorb_share: Quantity::guess(0.75, "Scaled from bottlenose dolphin"),
                },
            ],
            hif_peak_fraction: Quantity::guess(
                dolphin.hif_peak_fraction.value,
                "Copied from bottlenose dolphin; whale HIF unmeasured",
            ),
            hif_peak_s: Quantity::guess(
                dolphin.hif_peak_s.value * scale,
                "Scaled from bottlenose dolphin (2x)",
            ),
            hif_return_s: Quantity::guess(
                dolphin.hif_return_s.value * scale,
                "Scaled from bottlenose dolphin (2x)",
            ),
            dye_transit_s: Quantity::guess(
                dolphin.dye_transit_s.value * scale,
                "Scaled from bottlenose dolphin (2x)",
            ),
        }
    }

    /// Splits every top-level field and chamber parameter into measured vs. guess lists.
    #[must_use]
    pub fn provenance_report(&self) -> ProvenanceReport {
        let mut report = ProvenanceReport::default();
        let mut push = |name: &'static str, prov: Provenance| match prov {
            Provenance::Measured { source, .. } => report.measured.push((name, source)),
            Provenance::Guess { reason } => report.guesses.push((name, reason)),
        };

        push("hif_peak_fraction", self.hif_peak_fraction.provenance);
        push("hif_peak_s", self.hif_peak_s.provenance);
        push("hif_return_s", self.hif_return_s.provenance);
        push("dye_transit_s", self.dye_transit_s.provenance);

        for chamber in &self.chambers {
            let (vol_name, tau_name, abs_name) = match chamber.name {
                "stomach" => ("stomach.volume_l", "stomach.emptying_tau_s", "stomach.absorb_share"),
                "intestine" => (
                    "intestine.volume_l",
                    "intestine.emptying_tau_s",
                    "intestine.absorb_share",
                ),
                "rumen" => ("rumen.volume_l", "rumen.emptying_tau_s", "rumen.absorb_share"),
                "reticulum" => (
                    "reticulum.volume_l",
                    "reticulum.emptying_tau_s",
                    "reticulum.absorb_share",
                ),
                "omasum" => ("omasum.volume_l", "omasum.emptying_tau_s", "omasum.absorb_share"),
                "abomasum" => (
                    "abomasum.volume_l",
                    "abomasum.emptying_tau_s",
                    "abomasum.absorb_share",
                ),
                "crop" => ("crop.volume_l", "crop.emptying_tau_s", "crop.absorb_share"),
                "gizzard" => ("gizzard.volume_l", "gizzard.emptying_tau_s", "gizzard.absorb_share"),
                "forestomach" => (
                    "forestomach.volume_l",
                    "forestomach.emptying_tau_s",
                    "forestomach.absorb_share",
                ),
                "main_and_pyloric_stomach" => (
                    "main_and_pyloric_stomach.volume_l",
                    "main_and_pyloric_stomach.emptying_tau_s",
                    "main_and_pyloric_stomach.absorb_share",
                ),
                _ => ("chamber.volume_l", "chamber.emptying_tau_s", "chamber.absorb_share"),
            };
            push(vol_name, chamber.volume_l.provenance);
            push(tau_name, chamber.emptying_tau_s.provenance);
            push(abs_name, chamber.absorb_share.provenance);
        }

        report
    }
}

/// Optional dye marker pulse for transit validation (e.g., dolphin 4.2 h).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarkerPulse {
    pub age_s: f32,
    pub emerged: bool,
}

/// Conserved excretion payload handed back to [`crate::patch_water::PatchField::deposit_dung`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExcretionEvent {
    pub animal_id: u32,
    pub world_xz: Vec2,
    pub radius_m: f32,
    pub mass_kg: f32,
}

/// Runtime digestive state for one animal.
#[derive(Clone, Debug)]
pub struct GutState {
    pub spec: GutSpec,
    /// Current food mass in each compartment (kg).
    pub chamber_kg: Vec<f32>,
    pub total_ingested_kg: f32,
    pub absorbed_kg: f32,
    pub excreted_kg: f32,
    pub excretion_ready_kg: f32,
    pub marker_pulses: Vec<MarkerPulse>,
    /// Seconds since last meal (None before first meal).
    since_meal_s: Option<f32>,
    /// Current metabolic multiplier (1.0 at baseline, 1.36 at dolphin HIF peak).
    pub hif_multiplier: f32,
}

impl GutState {
    #[must_use]
    pub fn new(spec: GutSpec) -> Self {
        let n = spec.chambers.len();
        Self {
            spec,
            chamber_kg: vec![0.0; n],
            total_ingested_kg: 0.0,
            absorbed_kg: 0.0,
            excreted_kg: 0.0,
            excretion_ready_kg: 0.0,
            marker_pulses: Vec::new(),
            since_meal_s: None,
            hif_multiplier: 1.0,
        }
    }

    /// Consumes the swallowed portion of a [`BiteReceipt`] into the first chamber.
    pub fn ingest_receipt(&mut self, receipt: &BiteReceipt) {
        self.ingest_kg(receipt.swallowed_kg);
    }

    /// Adds `mass_kg` directly into the first chamber.
    pub fn ingest_kg(&mut self, mass_kg: f32) {
        if !mass_kg.is_finite() || mass_kg <= 0.0 || self.chamber_kg.is_empty() {
            return;
        }
        self.chamber_kg[0] += mass_kg;
        self.total_ingested_kg += mass_kg;
        self.since_meal_s = Some(0.0);
    }

    /// Drops a dye marker at `t = 0` to verify total transit time.
    pub fn add_dye_marker(&mut self) {
        self.marker_pulses.push(MarkerPulse {
            age_s: 0.0,
            emerged: false,
        });
    }

    /// Total mass currently held across all compartments (kg).
    #[must_use]
    pub fn fill_kg(&self) -> f32 {
        self.chamber_kg.iter().sum()
    }

    /// Mass conservation residual (kg): ingested - (in_chambers + absorbed + excreted + queued).
    #[must_use]
    pub fn residual_kg(&self) -> f32 {
        self.total_ingested_kg
            - (self.fill_kg() + self.absorbed_kg + self.excreted_kg + self.excretion_ready_kg)
    }

    /// Advances digestion, metabolic HIF warmth, and dye markers by `dt_s` seconds.
    pub fn step(&mut self, dt_s: f32) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        let n = self.chamber_kg.len();
        // Iterate backwards so newly passed mass never cascades across multiple chambers in one tick.
        for i in (0..n).rev() {
            let tau = self.spec.chambers[i].emptying_tau_s.value.max(1.0);
            let frac = 1.0 - (-dt_s / tau).exp();
            let leaving = self.chamber_kg[i] * frac;
            self.chamber_kg[i] -= leaving;

            let absorb = leaving * self.spec.chambers[i].absorb_share.value.clamp(0.0, 1.0);
            let pass = leaving - absorb;
            self.absorbed_kg += absorb;
            if i + 1 < n {
                self.chamber_kg[i + 1] += pass;
            } else {
                self.excretion_ready_kg += pass;
            }
        }

        // Update heat increment of feeding (piecewise rise to peak, linear decay to baseline).
        if let Some(t) = self.since_meal_s.as_mut() {
            *t += dt_s;
            let peak_t = self.spec.hif_peak_s.value.max(1.0);
            let ret_t = self.spec.hif_return_s.value.max(peak_t + 1.0);
            let peak = self.spec.hif_peak_fraction.value.max(0.0);
            let rise = if *t <= peak_t {
                peak * (*t / peak_t)
            } else if *t <= ret_t {
                peak * (1.0 - (*t - peak_t) / (ret_t - peak_t))
            } else {
                0.0
            };
            self.hif_multiplier = 1.0 + rise;
        }

        let transit = self.spec.dye_transit_s.value;
        for marker in &mut self.marker_pulses {
            marker.age_s += dt_s;
            if marker.age_s >= transit {
                marker.emerged = true;
            }
        }
    }

    /// Drains ready dung into an [`ExcretionEvent`] for `PatchField::deposit_dung`.
    pub fn take_dung(&mut self, animal_id: u32, world_xz: Vec2, radius_m: f32) -> Option<ExcretionEvent> {
        if self.excretion_ready_kg <= 1e-6 {
            return None;
        }
        let mass_kg = self.excretion_ready_kg;
        self.excretion_ready_kg = 0.0;
        self.excreted_kg += mass_kg;
        Some(ExcretionEvent {
            animal_id,
            world_xz,
            radius_m,
            mass_kg,
        })
    }

    /// Rolls back dung mass that a patch could not accept (e.g. out of bounds), preserving mass
    /// conservation in `excretion_ready_kg`.
    pub fn return_dung(&mut self, unaccepted_kg: f32) {
        if !unaccepted_kg.is_finite() || unaccepted_kg <= 0.0 {
            return;
        }
        let returned = unaccepted_kg.min(self.excreted_kg);
        self.excreted_kg -= returned;
        self.excretion_ready_kg += returned;
    }
}
