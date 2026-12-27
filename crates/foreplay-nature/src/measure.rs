// SPDX-License-Identifier: MPL-2.0
//! Part 4: Rushes feeding-head landmarks, held-back clip splits, scene match gates, rights
//! tracking, and the Eris feeding-spot queue handoff.

use crate::provenance::Quantity;

/// Identifies one of the six scenes in the real-nature wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SceneId {
    LionsZebra,
    EagleMouse,
    CowsGrass,
    PlantsYear,
    BearSalmon,
    DolphinWhale,
}

/// Every scene fits on [`ClipSplit::Fit`] clips and keeps one [`ClipSplit::HoldBack`] clip strictly
/// for the final check so movement is learned rather than memorized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClipSplit {
    Fit,
    HoldBack,
}

/// Footage rights metadata. No third-party footage or frames may be committed to git.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClipRights {
    pub owner: &'static str,
    pub non_commercial_only: bool,
    pub permission_required_to_publish_or_train: bool,
    /// Always `false` for third-party reference footage.
    pub allowed_in_repo: bool,
}

/// Metadata for a reference clip measured by Rushes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClipRecord {
    pub id: &'static str,
    pub scene: SceneId,
    pub split: ClipSplit,
    pub side_view: bool,
    pub still_camera: bool,
    pub no_cuts: bool,
    pub rights: ClipRights,
    pub note: &'static str,
}

impl ClipRecord {
    /// True when the clip meets Rushes' ideal capture bar (side view, still camera, no cuts)
    /// and does not violate repository footage rules.
    #[must_use]
    pub const fn is_ready_for_measurement(&self) -> bool {
        self.side_view && self.still_camera && self.no_cuts && !self.rights.allowed_in_repo
    }
}

/// Landmarks for the Week 1 `foreplay-rushes` feeding-head test (separate from Bird / Swimmer).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeedingHeadSpots {
    pub anchor: Option<[f32; 2]>,
    pub neck_base: Option<[f32; 2]>,
    pub head_center: Option<[f32; 2]>,
    pub jaw_upper_tip: Option<[f32; 2]>,
    pub jaw_lower_tip: Option<[f32; 2]>,
    pub food_grip: Option<[f32; 2]>,
}

impl FeedingHeadSpots {
    /// Ordered names matching `foreplay-rushes`'s spot array style.
    pub const NAMES: [&'static str; 6] = [
        "anchor",
        "neck base",
        "head center",
        "upper jaw tip",
        "lower jaw tip",
        "food grip",
    ];

    #[must_use]
    pub const fn has_required_landmarks(&self) -> bool {
        self.neck_base.is_some()
            && self.head_center.is_some()
            && self.jaw_upper_tip.is_some()
            && self.jaw_lower_tip.is_some()
    }
}

/// Quantitative target used to check a finished film against the cited literature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneGate {
    pub scene: SceneId,
    pub metric: &'static str,
    pub unit: &'static str,
    pub low: Quantity<f32>,
    pub high: Quantity<f32>,
}

impl SceneGate {
    /// True when the gate is a real non-degenerate interval (`low < high`).
    #[must_use]
    pub fn is_interval(&self) -> bool {
        self.low.value.is_finite()
            && self.high.value.is_finite()
            && self.low.value < self.high.value
    }

    #[must_use]
    pub fn contains(&self, measured: f32) -> bool {
        measured >= self.low.value && measured <= self.high.value
    }
}

/// All quantitative gates extracted from the real-nature brief.
///
/// The 3 published range gates (`0.65..=0.80`, `32.0..=41.0`, `0.51..=0.68`) use their exact
/// literature bounds. The 14 single-estimate gates carry modest `±5%` or `±10%` matching
/// tolerances around the cited estimate.
#[must_use]
pub fn all_scene_gates() -> Vec<SceneGate> {
    vec![
        SceneGate {
            scene: SceneId::LionsZebra,
            metric: "edible_ungulate_fraction",
            unit: "share",
            low: Quantity::measured(0.65, "brief:lions-zebra", "65% edible floor"),
            high: Quantity::measured(0.80, "brief:lions-zebra", "80% edible ceiling"),
        },
        SceneGate {
            scene: SceneId::LionsZebra,
            metric: "lioness_intake_per_carcass",
            unit: "kg",
            low: Quantity::measured(28.8, "https://pmc.ncbi.nlm.nih.gov/articles/PMC12304429", "-10% matching tolerance around lioness estimate (~32 kg)"),
            high: Quantity::measured(35.2, "https://pmc.ncbi.nlm.nih.gov/articles/PMC12304429", "+10% matching tolerance around lioness estimate (~32 kg)"),
        },
        SceneGate {
            scene: SceneId::LionsZebra,
            metric: "male_lion_intake_per_carcass",
            unit: "kg",
            low: Quantity::measured(38.7, "https://pmc.ncbi.nlm.nih.gov/articles/PMC12304429", "-10% matching tolerance around male estimate (~43 kg)"),
            high: Quantity::measured(47.3, "https://pmc.ncbi.nlm.nih.gov/articles/PMC12304429", "+10% matching tolerance around male estimate (~43 kg)"),
        },
        SceneGate {
            scene: SceneId::EagleMouse,
            metric: "pieces_from_14g_mouse",
            unit: "pieces",
            low: Quantity::measured(31.5, "https://static02.nmbu.no/mina/studier/moppgaver/2010-Ostbye.pdf", "-10% matching tolerance around kestrel mean (35)"),
            high: Quantity::measured(38.5, "https://static02.nmbu.no/mina/studier/moppgaver/2010-Ostbye.pdf", "+10% matching tolerance around kestrel mean (35)"),
        },
        SceneGate {
            scene: SceneId::EagleMouse,
            metric: "chick_first_self_feed_age",
            unit: "days",
            low: Quantity::measured(32.0, "https://static02.nmbu.no/mina/studier/moppgaver/2023-Odden.pdf", "nest 1"),
            high: Quantity::measured(41.0, "https://static02.nmbu.no/mina/studier/moppgaver/2015-Nygard.pdf", "nest 2"),
        },
        SceneGate {
            scene: SceneId::CowsGrass,
            metric: "cow_bite_rate",
            unit: "bites/min",
            low: Quantity::measured(58.9, "brief:cows-grass", "-5% matching tolerance around measured cow grazing rate (62)"),
            high: Quantity::measured(65.1, "brief:cows-grass", "+5% matching tolerance around measured cow grazing rate (62)"),
        },
        SceneGate {
            scene: SceneId::CowsGrass,
            metric: "horse_bite_length_share",
            unit: "share",
            low: Quantity::measured(0.51, "https://www.cambridge.org/core/journals/animal-science/article/influence-of-sward-height-on-bite-dimensions-of-horses/2E14ADBEB2F95DD9BCCFD4B4626FAC7F", "horse min"),
            high: Quantity::measured(0.68, "https://www.cambridge.org/core/journals/animal-science/article/influence-of-sward-height-on-bite-dimensions-of-horses/2E14ADBEB2F95DD9BCCFD4B4626FAC7F", "horse max"),
        },
        SceneGate {
            scene: SceneId::PlantsYear,
            metric: "ryegrass_stop_growth",
            unit: "hours",
            low: Quantity::measured(72.2, "https://pmc.ncbi.nlm.nih.gov/articles/PMC6440318", "-5% matching tolerance around stopped growing (~76 h)"),
            high: Quantity::measured(79.8, "https://pmc.ncbi.nlm.nih.gov/articles/PMC6440318", "+5% matching tolerance around stopped growing (~76 h)"),
        },
        SceneGate {
            scene: SceneId::PlantsYear,
            metric: "ryegrass_wilted_rwc_120h",
            unit: "share",
            low: Quantity::measured(0.243, "https://pmc.ncbi.nlm.nih.gov/articles/PMC6440318", "-10% matching tolerance around 27% after 120 h dry"),
            high: Quantity::measured(0.297, "https://pmc.ncbi.nlm.nih.gov/articles/PMC6440318", "+10% matching tolerance around 27% after 120 h dry"),
        },
        SceneGate {
            scene: SceneId::PlantsYear,
            metric: "ryegrass_recovery_rwc_8h",
            unit: "share",
            low: Quantity::measured(0.874, "https://pmc.ncbi.nlm.nih.gov/articles/PMC6440318", "-5% matching tolerance around 92% 8 h post-watering"),
            high: Quantity::measured(0.966, "https://pmc.ncbi.nlm.nih.gov/articles/PMC6440318", "+5% matching tolerance around 92% 8 h post-watering"),
        },
        SceneGate {
            scene: SceneId::BearSalmon,
            metric: "sockeye_catch_time",
            unit: "s",
            low: Quantity::measured(162.0, "https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=2695&context=wnan", "-10% matching tolerance around 3:00 mean (180 s)"),
            high: Quantity::measured(198.0, "https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=2695&context=wnan", "+10% matching tolerance around 3:00 mean (180 s)"),
        },
        SceneGate {
            scene: SceneId::BearSalmon,
            metric: "sockeye_eat_time",
            unit: "s",
            low: Quantity::measured(131.4, "https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=2695&context=wnan", "-10% matching tolerance around 2:26 mean (146 s)"),
            high: Quantity::measured(160.6, "https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=2695&context=wnan", "+10% matching tolerance around 2:26 mean (146 s)"),
        },
        SceneGate {
            scene: SceneId::DolphinWhale,
            metric: "bottlenose_feeding_cycle",
            unit: "s",
            low: Quantity::measured(0.817, "https://cob.silverchair.com/jeb/article-split/208/19/3721/15850/Feeding-kinematics-of-Kogia-and-Tursiops", "-5% matching tolerance around 0.86 s movement"),
            high: Quantity::measured(0.903, "https://cob.silverchair.com/jeb/article-split/208/19/3721/15850/Feeding-kinematics-of-Kogia-and-Tursiops", "+5% matching tolerance around 0.86 s movement"),
        },
        SceneGate {
            scene: SceneId::DolphinWhale,
            metric: "bottlenose_hif_peak_rise",
            unit: "share",
            low: Quantity::measured(0.324, "https://mmru.ubc.ca/wp-content/pdfs/Dolphin%20HIF%20jeb251474.pdf", "-10% matching tolerance around +36% at 1 h"),
            high: Quantity::measured(0.396, "https://mmru.ubc.ca/wp-content/pdfs/Dolphin%20HIF%20jeb251474.pdf", "+10% matching tolerance around +36% at 1 h"),
        },
        SceneGate {
            scene: SceneId::DolphinWhale,
            metric: "bottlenose_dye_transit",
            unit: "hours",
            low: Quantity::measured(3.99, "https://churashima.okinawa/en/ocrc/marine_organisms/report/1651813041/", "-5% matching tolerance around 4.2 h transit"),
            high: Quantity::measured(4.41, "https://churashima.okinawa/en/ocrc/marine_organisms/report/1651813041/", "+5% matching tolerance around 4.2 h transit"),
        },
        SceneGate {
            scene: SceneId::DolphinWhale,
            metric: "bottlenose_first_stomach_empty",
            unit: "hours",
            low: Quantity::measured(9.0, "https://devlists.uvic.ca/archives/list/marmam@devlists.uvic.ca/thread/CLJNLLGKCVSZMXQLCUX6XBWR6BSORTKU/", "-10% matching tolerance around ~10 h"),
            high: Quantity::measured(11.0, "https://devlists.uvic.ca/archives/list/marmam@devlists.uvic.ca/thread/CLJNLLGKCVSZMXQLCUX6XBWR6BSORTKU/", "+10% matching tolerance around ~10 h"),
        },
        SceneGate {
            scene: SceneId::DolphinWhale,
            metric: "blue_whale_gulp_volume",
            unit: "m^3",
            low: Quantity::measured(72.0, "https://pmc.ncbi.nlm.nih.gov/articles/PMC4646804", "-10% matching tolerance around ~80 m^3 in 7 s"),
            high: Quantity::measured(88.0, "https://pmc.ncbi.nlm.nih.gov/articles/PMC4646804", "+10% matching tolerance around ~80 m^3 in 7 s"),
        },
    ]
}

/// One feeding position around a carcass or creek (handoff contract for Eris).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeedingSlot {
    pub slot_id: u32,
    pub occupant_id: Option<u32>,
    /// Higher value wins when two animals push for the same spot (e.g., dominant male).
    pub dominance: f32,
    pub eaten_kg: f32,
    pub target_kg: f32,
}

/// Simple deterministic slot queue for Eris (who eats first, pushing, and fullness).
#[derive(Clone, Debug, Default)]
pub struct FeedingQueue {
    pub slots: Vec<FeedingSlot>,
}

/// Result of requesting a feeding spot around a carcass or creek.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimOutcome {
    /// Took an open spot.
    Claimed,
    /// Took a spot by displacing a lower-dominance occupant.
    Displaced(u32),
    /// All spots are held by equal or stronger animals.
    Denied,
}

impl FeedingQueue {
    #[must_use]
    pub fn with_spots(count: u32) -> Self {
        Self {
            slots: (0..count)
                .map(|slot_id| FeedingSlot {
                    slot_id,
                    occupant_id: None,
                    dominance: 0.0,
                    eaten_kg: 0.0,
                    target_kg: 0.0,
                })
                .collect(),
        }
    }

    /// Assigns `animal_id` to an open spot, updates its slot in place if already occupying one,
    /// or displaces a weaker occupant if `dominance` is strictly higher.
    pub fn claim(&mut self, animal_id: u32, dominance: f32, target_kg: f32) -> ClaimOutcome {
        if !dominance.is_finite() || dominance < 0.0 || !target_kg.is_finite() || target_kg <= 0.0 {
            return ClaimOutcome::Denied;
        }
        if let Some(existing) = self.slots.iter_mut().find(|s| s.occupant_id == Some(animal_id)) {
            if target_kg <= existing.eaten_kg {
                existing.occupant_id = None;
                existing.dominance = 0.0;
                existing.eaten_kg = 0.0;
                existing.target_kg = 0.0;
            } else {
                existing.dominance = dominance;
                existing.target_kg = target_kg;
            }
            return ClaimOutcome::Claimed;
        }
        if let Some(s) = self.slots.iter_mut().find(|s| s.occupant_id.is_none()) {
            s.occupant_id = Some(animal_id);
            s.dominance = dominance;
            s.eaten_kg = 0.0;
            s.target_kg = target_kg;
            return ClaimOutcome::Claimed;
        }
        if let Some(weakest) = self
            .slots
            .iter_mut()
            .filter(|s| s.dominance < dominance)
            .min_by(|a, b| a.dominance.total_cmp(&b.dominance))
        {
            let displaced = weakest.occupant_id;
            weakest.occupant_id = Some(animal_id);
            weakest.dominance = dominance;
            weakest.eaten_kg = 0.0;
            weakest.target_kg = target_kg;
            return match displaced {
                Some(id) => ClaimOutcome::Displaced(id),
                None => ClaimOutcome::Claimed,
            };
        }
        ClaimOutcome::Denied
    }

    /// Releases any slot held by `animal_id`. Returns `true` if a slot was cleared.
    pub fn release(&mut self, animal_id: u32) -> bool {
        let mut released = false;
        for s in &mut self.slots {
            if s.occupant_id == Some(animal_id) {
                s.occupant_id = None;
                s.dominance = 0.0;
                s.eaten_kg = 0.0;
                s.target_kg = 0.0;
                released = true;
            }
        }
        released
    }

    /// Records intake for an occupant and frees the slot once full.
    pub fn record_intake(&mut self, animal_id: u32, swallowed_kg: f32) {
        if !swallowed_kg.is_finite() || swallowed_kg <= 0.0 {
            return;
        }
        if let Some(s) = self.slots.iter_mut().find(|s| s.occupant_id == Some(animal_id)) {
            s.eaten_kg += swallowed_kg;
            if s.target_kg > 0.0 && s.eaten_kg >= s.target_kg {
                s.occupant_id = None;
                s.dominance = 0.0;
                s.eaten_kg = 0.0;
                s.target_kg = 0.0;
            }
        }
    }
}
