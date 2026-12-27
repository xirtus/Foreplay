// SPDX-License-Identifier: MPL-2.0
//! Part 1: Bites, cuts, soft Gaussian grass sweeps, and mass-conserving intake ledgers.
//!
//! Lions tearing a zebra haunch, an eagle tearing a mouse for chicks, a bear catching and eating
//! a salmon, and a cow sweeping grass into its mouth all report the same [`BiteReceipt`].

use bevy_math::{Vec2, Vec3};

use crate::provenance::Quantity;

/// Ordered phase of one feeding action. Scenes use the subset that matches their animal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BitePhase {
    Approach,
    /// Feet or talons pin prey (e.g., eagle/hawk pinning between feet).
    Pin,
    Grip,
    /// Cheek teeth, bill edge, or jaws cut through skin/muscle.
    Shear,
    /// Neck and back pull a strip free.
    Pull,
    /// Bill-to-bill transfer to young (e.g., eagle mother to chick).
    HandOver,
    Chew,
    Swallow,
}

/// Physical form of the food source being bitten.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PreyKind {
    /// Opened carcass backed by `foreplay-rive` (`Rive`/`Meat`) or prepared game stages.
    Carcass,
    /// Small discrete prey (mouse, hare, salmon).
    DiscretePrey,
    /// Blade-by-blade grass heightfield cut by a [`MouthKernel`].
    Sward,
    /// Leaves, browse, or berries.
    PlantPart,
}

/// Nutritional / anatomical tissue class taken in a bite.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FoodClass {
    Muscle,
    Fat,
    Offal,
    Roe,
    Brain,
    Hump,
    WholeFish,
    WholeSmallMammal,
    GrassBlade,
    Bone,
}

/// Soft Gaussian mouth kernel used to graze grass (works for cow, horse, deer, and hare).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MouthKernel {
    /// World (x, z) centre of the grazing sweep (m).
    pub center_xz: Vec2,
    /// Gaussian standard deviation (m). Cut stops at `3.0 * sigma_m`.
    pub sigma_m: f32,
    /// Target height above ground to which blades are swept/cut (m).
    pub cut_height_m: f32,
    /// Bite strength in 0..1 (1 removes down to `cut_height_m` at the centre).
    pub strength: f32,
    /// Measured bite cadence (bites/min), e.g., 62.0 for cows.
    pub bite_rate_per_min: f32,
}

impl MouthKernel {
    #[must_use]
    pub fn reach_m(&self) -> f32 {
        (self.sigma_m.max(0.0) * 3.0).max(0.0)
    }

    /// Gaussian weight in 0..=1 at world `(x, z)`. Zero outside `3 * sigma_m`.
    #[must_use]
    pub fn weight_at(&self, xz: Vec2) -> f32 {
        if self.sigma_m <= 0.0 || !self.sigma_m.is_finite() || !self.strength.is_finite() {
            return 0.0;
        }
        let d2 = xz.distance_squared(self.center_xz);
        let reach = self.reach_m();
        if d2 > reach * reach {
            return 0.0;
        }
        let s2 = self.sigma_m * self.sigma_m;
        (-0.5 * d2 / s2).exp() * self.strength.clamp(0.0, 1.0)
    }

    /// Cow preset: 62 bites/min (measured in brief; bite depth depends mostly on pasture).
    #[must_use]
    pub fn cow(center_xz: Vec2, sward_height_m: f32) -> Self {
        Self {
            center_xz,
            sigma_m: 0.075,
            cut_height_m: (sward_height_m * 0.45).max(0.02),
            strength: 1.0,
            bite_rate_per_min: COW_BITE_RATE_PER_MIN.value,
        }
    }

    /// Horse preset: takes 51–68% of grass length per bite (midpoint 0.595 removed).
    #[must_use]
    pub fn horse(center_xz: Vec2, sward_height_m: f32) -> Self {
        let taken = 0.5 * (HORSE_BITE_FRACTION_MIN.value + HORSE_BITE_FRACTION_MAX.value);
        Self {
            center_xz,
            sigma_m: 0.060,
            cut_height_m: (sward_height_m * (1.0 - taken)).max(0.015),
            strength: 1.0,
            bite_rate_per_min: 48.0,
        }
    }
}

/// Request sent by any eater to a [`BiteTarget`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiteRequest {
    pub eater_id: u32,
    pub target_id: u32,
    pub prey_kind: PreyKind,
    pub food_class: FoodClass,
    pub phase: BitePhase,
    /// Requested mass to remove (kg). Ignored for [`PreyKind::Sward`] when `mouth_kernel` is set.
    pub requested_kg: f32,
    /// Optional cap on discrete torn pieces (e.g., kestrel/eagle tearing a mouse).
    pub max_pieces: u32,
    pub world_pos: Vec3,
    pub pull_dir: Vec3,
    pub mouth_kernel: Option<MouthKernel>,
}

/// Conserved result of a bite.
///
/// Invariant: `removed_kg == swallowed_kg + dropped_kg` (within floating-point rounding).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiteReceipt {
    pub eater_id: u32,
    pub target_id: u32,
    pub food_class: FoodClass,
    /// Total mass taken off the source (kg).
    pub removed_kg: f32,
    /// Mass actually delivered into the eater's gut/mouth (kg).
    pub swallowed_kg: f32,
    /// Mass torn loose and dropped on ground/water (kg).
    pub dropped_kg: f32,
    /// Discrete pieces produced (e.g., 35 pieces for a 14 g mouse fed to kestrel chicks).
    pub pieces: u32,
    /// Mass remaining on the source after this bite (kg).
    pub remaining_source_kg: f32,
    /// Mean torn-tip fraction in 0..=1 (relevant for grass blades).
    pub torn_tip_fraction: f32,
}

impl BiteReceipt {
    /// Builds a receipt enforcing mass conservation (`swallowed + dropped == removed`).
    #[must_use]
    pub fn conserved(
        eater_id: u32,
        target_id: u32,
        food_class: FoodClass,
        removed_kg: f32,
        dropped_kg: f32,
        pieces: u32,
        remaining_source_kg: f32,
    ) -> Self {
        let removed = if removed_kg.is_finite() {
            removed_kg.max(0.0)
        } else {
            0.0
        };
        let dropped = if dropped_kg.is_finite() {
            dropped_kg.clamp(0.0, removed)
        } else {
            0.0
        };
        let swallowed = (removed - dropped).max(0.0);
        let remaining = if remaining_source_kg.is_finite() {
            remaining_source_kg.max(0.0)
        } else {
            0.0
        };
        Self {
            eater_id,
            target_id,
            food_class,
            removed_kg: removed,
            swallowed_kg: swallowed,
            dropped_kg: dropped,
            pieces,
            remaining_source_kg: remaining,
            torn_tip_fraction: 0.0,
        }
    }

    #[must_use]
    pub fn with_torn_tip(mut self, torn_tip_fraction: f32) -> Self {
        self.torn_tip_fraction = if torn_tip_fraction.is_finite() {
            torn_tip_fraction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    #[must_use]
    pub fn empty(eater_id: u32, target_id: u32, food_class: FoodClass, remaining_source_kg: f32) -> Self {
        Self::conserved(eater_id, target_id, food_class, 0.0, 0.0, 0, remaining_source_kg)
    }

    /// Signed conservation error: `removed - (swallowed + dropped)` (kg).
    #[must_use]
    pub fn residual_kg(&self) -> f32 {
        self.removed_kg - (self.swallowed_kg + self.dropped_kg)
    }
}

/// Implemented by carcasses (`foreplay-rive`), discrete prey, and grass swards.
pub trait BiteTarget {
    fn remaining_kg(&self) -> f32;
    fn try_bite(&mut self, req: &BiteRequest) -> BiteReceipt;
}

/// Tracks mass balance across one kill/patch so the meat gone equals the meat in bellies + drops.
#[derive(Clone, Debug, PartialEq)]
pub struct MealLedger {
    pub target_id: u32,
    pub initial_kg: f32,
    pub removed_kg: f32,
    pub swallowed_kg: f32,
    pub dropped_kg: f32,
    pub pieces: u32,
}

impl MealLedger {
    #[must_use]
    pub fn new(target_id: u32, initial_kg: f32) -> Self {
        Self {
            target_id,
            initial_kg: if initial_kg.is_finite() {
                initial_kg.max(0.0)
            } else {
                0.0
            },
            removed_kg: 0.0,
            swallowed_kg: 0.0,
            dropped_kg: 0.0,
            pieces: 0,
        }
    }

    /// Records `receipt` only if `receipt.target_id == self.target_id`, all mass fields are
    /// finite and non-negative, and `|receipt.residual_kg()| <= 1e-4`.
    /// Returns `true` when accepted; leaves `self` untouched when rejected.
    pub fn try_record(&mut self, receipt: &BiteReceipt) -> bool {
        if receipt.target_id != self.target_id {
            return false;
        }
        if !receipt.removed_kg.is_finite()
            || !receipt.swallowed_kg.is_finite()
            || !receipt.dropped_kg.is_finite()
            || receipt.removed_kg < 0.0
            || receipt.swallowed_kg < 0.0
            || receipt.dropped_kg < 0.0
        {
            return false;
        }
        let residual = receipt.residual_kg();
        if !residual.is_finite() || residual.abs() > 1e-4 {
            return false;
        }
        self.removed_kg += receipt.removed_kg;
        self.swallowed_kg += receipt.swallowed_kg;
        self.dropped_kg += receipt.dropped_kg;
        self.pieces += receipt.pieces;
        true
    }

    pub fn record(&mut self, receipt: &BiteReceipt) {
        debug_assert_eq!(
            receipt.target_id, self.target_id,
            "MealLedger target mismatch: ledger {}, receipt {}",
            self.target_id, receipt.target_id
        );
        let _ = self.try_record(receipt);
    }

    #[must_use]
    pub fn remaining_kg(&self) -> f32 {
        (self.initial_kg - self.removed_kg).max(0.0)
    }

    #[must_use]
    pub fn edible_fraction_eaten(&self) -> f32 {
        if self.initial_kg <= 0.0 {
            0.0
        } else {
            self.swallowed_kg / self.initial_kg
        }
    }

    /// Conservation residual (kg). Always near 0 when every bite uses [`BiteReceipt::conserved`].
    #[must_use]
    pub fn residual_kg(&self) -> f32 {
        self.removed_kg - (self.swallowed_kg + self.dropped_kg)
    }
}

// --- Measured constants and named guesses from the real-nature brief ---

pub const LIONESS_KG_PER_CARCASS: Quantity<f32> = Quantity::measured(
    32.0,
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC12304429",
    "Estimated intake per lioness per carcass (~32 kg)",
);

pub const LION_MALE_KG_PER_CARCASS: Quantity<f32> = Quantity::measured(
    43.0,
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC12304429",
    "Estimated intake per male lion per carcass (~43 kg)",
);

pub const EDIBLE_UNGULATE_SHARE_MIN: Quantity<f32> = Quantity::measured(
    0.65,
    "brief:lions-zebra",
    "Lower bound of edible fraction of a hoofed animal (65%)",
);

pub const EDIBLE_UNGULATE_SHARE_MAX: Quantity<f32> = Quantity::measured(
    0.80,
    "brief:lions-zebra",
    "Upper bound of edible fraction of a hoofed animal (80%)",
);

pub const KESTREL_MOUSE_MASS_KG: Quantity<f32> = Quantity::measured(
    0.014,
    "https://static02.nmbu.no/mina/studier/moppgaver/2010-Ostbye.pdf",
    "Small mammal prey mass (~14 g) torn for chicks",
);

pub const KESTREL_MOUSE_PIECES: Quantity<u32> = Quantity::measured(
    35,
    "https://static02.nmbu.no/mina/studier/moppgaver/2010-Ostbye.pdf",
    "Average pieces torn from a ~14 g small mammal by kestrel mothers",
);

pub const EAGLE_AVG_PREY_KG: Quantity<f32> = Quantity::measured(
    0.912,
    "https://static02.nmbu.no/mina/studier/moppgaver/2015-Nygard.pdf",
    "Mean prey mass in one filmed golden eagle pair (912 g)",
);

pub const COW_BITE_RATE_PER_MIN: Quantity<f32> = Quantity::measured(
    62.0,
    "brief:cows-grass",
    "Measured cow grazing cadence (62 bites/min)",
);

pub const HORSE_BITE_FRACTION_MIN: Quantity<f32> = Quantity::measured(
    0.51,
    "https://www.cambridge.org/core/journals/animal-science/article/influence-of-sward-height-on-bite-dimensions-of-horses/2E14ADBEB2F95DD9BCCFD4B4626FAC7F",
    "Lower bound of grass length taken per horse bite (51%)",
);

pub const HORSE_BITE_FRACTION_MAX: Quantity<f32> = Quantity::measured(
    0.68,
    "https://www.cambridge.org/core/journals/animal-science/article/influence-of-sward-height-on-bite-dimensions-of-horses/2E14ADBEB2F95DD9BCCFD4B4626FAC7F",
    "Upper bound of grass length taken per horse bite (68%)",
);

pub const BEAR_SALMON_CATCH_S: Quantity<f32> = Quantity::measured(
    180.0,
    "https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=2695&context=wnan",
    "Mean time for a bear to catch a sockeye salmon (3:00 min)",
);

pub const BEAR_SALMON_EAT_S: Quantity<f32> = Quantity::measured(
    146.0,
    "https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=2695&context=wnan",
    "Mean time for a bear to eat a sockeye salmon (2:26 min)",
);

pub const DOLPHIN_FEEDING_CYCLE_S: Quantity<f32> = Quantity::measured(
    0.86,
    "https://cob.silverchair.com/jeb/article-split/208/19/3721/15850/Feeding-kinematics-of-Kogia-and-Tursiops",
    "Bottlenose feeding movement duration (~0.86 s)",
);

pub const DOLPHIN_JAW_GAPE_DEG: Quantity<f32> = Quantity::measured(
    25.0,
    "https://cob.silverchair.com/jeb/article-split/208/19/3721/15850/Feeding-kinematics-of-Kogia-and-Tursiops",
    "Bottlenose peak jaw opening angle (~25 deg)",
);

pub const BLUE_WHALE_GULP_M3: Quantity<f32> = Quantity::measured(
    80.0,
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC4646804",
    "Blue whale lunge gulp volume (~80 m^3)",
);

pub const BLUE_WHALE_GULP_S: Quantity<f32> = Quantity::measured(
    7.0,
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC4646804",
    "Blue whale lunge gulp duration (~7 s)",
);

/// Explicitly unmeasured parameter from the brief.
pub const FLESH_TEAR_RESISTANCE_SCALE: Quantity<f32> = Quantity::guess(
    1.0,
    "No usable measurement of flesh tear resistance found in first search; scale relative to foreplay-rive Grain::MUSCLE",
);
