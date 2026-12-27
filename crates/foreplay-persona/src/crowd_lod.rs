// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Shared 10,000-person crowd LOD policy, hysteresis & attention-masked swap
//! contract, stochastic cross-fade helpers, and deterministic `GENNY` town
//! square population layout (`xirtus/Foreplay#1056`).
//!
//! All runtime LOD evaluation and swap-gating primitives are allocation-free
//! and `#![forbid(unsafe_code)]`, interoperating directly with
//! [`PersonaLodTier`] and the 82 real identities in [`GENNY`].

use crate::ecs_components::PersonaLodTier;
use crate::face_cast::{CastMember, GENNY};
use crate::scalp_hair::HairStyle;
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// Reference standing human height in meters used to calibrate default LOD distances.
pub const DEFAULT_REFERENCE_HEIGHT_M: f32 = 1.72;
/// Reference vertical field of view in radians (`50°`) at 1080p.
pub const DEFAULT_REFERENCE_VFOV_RAD: f32 = 50.0 * PI / 180.0;
/// Reference viewport height in pixels (`1080p`).
pub const DEFAULT_REFERENCE_VIEWPORT_HEIGHT_PX: f32 = 1080.0;

/// Default camera angular speed threshold (rad/s) above which discrete LOD swaps
/// are visually masked by motion (`#1056` Wild Idea #3).
pub const DEFAULT_TURN_MASK_RAD_S: f32 = 0.45;
/// Default overshoot beyond the hysteresis threshold (meters) where a deferred
/// swap is forced even on a still, visible camera.
pub const DEFAULT_FORCED_EMERGENCY_MARGIN_M: f32 = 4.0;

/// Minimum guaranteed pairwise spacing (meters) in the generated square layout.
pub const DEFAULT_MIN_SEPARATION_M: f32 = 1.15;
/// Half-width (meters) of the clear `+Z` walk-in sightline corridor in front of the hero.
pub const DEFAULT_WALKIN_CORRIDOR_HALF_WIDTH_M: f32 = 2.6;

/// Number of coarse silhouette archetype buckets (`2 sex × 3 hair silhouette × 2 build`).
pub const CROWD_ARCHETYPE_COUNT: u16 = 12;

/// Gait cycle: calm standing weight-shift.
pub const GAIT_IDLE_SHIFT: u8 = 0;
/// Gait cycle: relaxed town-square stroll.
pub const GAIT_STROLL: u8 = 1;
/// Gait cycle: brisk purposeful walk.
pub const GAIT_BRISK_WALK: u8 = 2;
/// Gait cycle: conversing sway and subtle gesture cadence.
pub const GAIT_CONVERSING_SWAY: u8 = 3;

/// Distance and screen-height thresholds mapping a person to [`PersonaLodTier`].
///
/// Defaults are calibrated for a `1.72 m` human at `1080p` and `50°` vertical FOV:
/// - `HeroLod0`: `< 10.0 m` (full finished person, never thin copies up close)
/// - `NearLod1`: `10.0..26.0 m`
/// - `CrowdLod2`: `26.0..52.0 m`
/// - `ImpostorLod3`: `>= 52.0 m`
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrowdLodThresholds {
    /// Maximum distance (meters) for [`PersonaLodTier::HeroLod0`].
    pub hero_max_m: f32,
    /// Maximum distance (meters) for [`PersonaLodTier::NearLod1`].
    pub near_max_m: f32,
    /// Maximum distance (meters) for [`PersonaLodTier::CrowdLod2`].
    pub crowd_max_m: f32,
    /// Minimum projected vertical screen fraction (`0..1`) for [`PersonaLodTier::HeroLod0`].
    pub hero_min_screen_frac: f32,
    /// Minimum projected vertical screen fraction (`0..1`) for [`PersonaLodTier::NearLod1`].
    pub near_min_screen_frac: f32,
    /// Minimum projected vertical screen fraction (`0..1`) for [`PersonaLodTier::CrowdLod2`].
    pub crowd_min_screen_frac: f32,
}

impl Default for CrowdLodThresholds {
    fn default() -> Self {
        let hero_max_m = 10.0;
        let near_max_m = 26.0;
        let crowd_max_m = 52.0;
        Self {
            hero_max_m,
            near_max_m,
            crowd_max_m,
            hero_min_screen_frac: Self::projected_screen_frac(
                hero_max_m,
                DEFAULT_REFERENCE_HEIGHT_M,
                DEFAULT_REFERENCE_VFOV_RAD,
            ),
            near_min_screen_frac: Self::projected_screen_frac(
                near_max_m,
                DEFAULT_REFERENCE_HEIGHT_M,
                DEFAULT_REFERENCE_VFOV_RAD,
            ),
            crowd_min_screen_frac: Self::projected_screen_frac(
                crowd_max_m,
                DEFAULT_REFERENCE_HEIGHT_M,
                DEFAULT_REFERENCE_VFOV_RAD,
            ),
        }
    }
}

impl CrowdLodThresholds {
    /// Computes the projected vertical fraction of the viewport (`height_px / viewport_height_px`)
    /// occupied by a person of `person_height_m` at `distance_m` under vertical FOV `vfov_rad`.
    #[inline]
    #[must_use]
    pub fn projected_screen_frac(distance_m: f32, person_height_m: f32, vfov_rad: f32) -> f32 {
        let safe_dist = distance_m.max(0.05);
        let safe_height = person_height_m.max(0.1);
        let half_fov = (vfov_rad * 0.5).clamp(0.01, PI * 0.49);
        let full_height_at_dist = 2.0 * safe_dist * half_fov.tan();
        safe_height / full_height_at_dist.max(1e-4)
    }

    /// Computes projected vertical height in pixels for a viewport of `viewport_height_px`.
    #[inline]
    #[must_use]
    pub fn projected_screen_px(
        distance_m: f32,
        person_height_m: f32,
        vfov_rad: f32,
        viewport_height_px: f32,
    ) -> f32 {
        Self::projected_screen_frac(distance_m, person_height_m, vfov_rad)
            * viewport_height_px.max(1.0)
    }

    /// Converts an arbitrary `(distance_m, person_height_m, vfov_rad)` into the
    /// equivalent reference distance (at `1.72 m` height and `50°` vFOV) with the
    /// same projected screen height.
    #[inline]
    #[must_use]
    pub fn effective_distance_m(distance_m: f32, person_height_m: f32, vfov_rad: f32) -> f32 {
        let safe_dist = distance_m.max(0.0);
        let height_ratio = DEFAULT_REFERENCE_HEIGHT_M / person_height_m.max(0.25);
        let half_fov = (vfov_rad * 0.5).clamp(0.01, PI * 0.49);
        let ref_half_fov = DEFAULT_REFERENCE_VFOV_RAD * 0.5;
        let fov_ratio = half_fov.tan() / ref_half_fov.tan();
        safe_dist * height_ratio * fov_ratio
    }

    /// Classifies a camera distance (meters) without hysteresis.
    #[inline]
    #[must_use]
    pub fn classify_distance(&self, distance_m: f32) -> PersonaLodTier {
        if distance_m < self.hero_max_m {
            PersonaLodTier::HeroLod0
        } else if distance_m < self.near_max_m {
            PersonaLodTier::NearLod1
        } else if distance_m < self.crowd_max_m {
            PersonaLodTier::CrowdLod2
        } else {
            PersonaLodTier::ImpostorLod3
        }
    }

    /// Classifies a projected vertical screen fraction (`0..1`) without hysteresis.
    #[inline]
    #[must_use]
    pub fn classify_screen_frac(&self, screen_frac: f32) -> PersonaLodTier {
        if screen_frac > self.hero_min_screen_frac {
            PersonaLodTier::HeroLod0
        } else if screen_frac > self.near_min_screen_frac {
            PersonaLodTier::NearLod1
        } else if screen_frac > self.crowd_min_screen_frac {
            PersonaLodTier::CrowdLod2
        } else {
            PersonaLodTier::ImpostorLod3
        }
    }

    /// Classifies a person using both camera distance and projected screen height
    /// (taking height and camera vFOV into account).
    #[inline]
    #[must_use]
    pub fn classify_projected(
        &self,
        distance_m: f32,
        person_height_m: f32,
        vfov_rad: f32,
    ) -> PersonaLodTier {
        self.classify_distance(Self::effective_distance_m(
            distance_m,
            person_height_m,
            vfov_rad,
        ))
    }

    /// Returns the distance boundary between tier `rank` (`0..=2`) and `rank + 1`.
    #[inline]
    #[must_use]
    pub const fn boundary_distance(&self, lower_tier_rank: u8) -> f32 {
        match lower_tier_rank {
            0 => self.hero_max_m,
            1 => self.near_max_m,
            _ => self.crowd_max_m,
        }
    }
}

/// Numeric rank (`0 = HeroLod0 ..= 3 = ImpostorLod3`) for ordered LOD comparisons.
#[inline]
#[must_use]
pub const fn lod_tier_rank(tier: PersonaLodTier) -> u8 {
    match tier {
        PersonaLodTier::HeroLod0 => 0,
        PersonaLodTier::NearLod1 => 1,
        PersonaLodTier::CrowdLod2 => 2,
        PersonaLodTier::ImpostorLod3 => 3,
    }
}

/// Converts a numeric rank (`0..=3`, clamped) back to [`PersonaLodTier`].
#[inline]
#[must_use]
pub const fn lod_tier_from_rank(rank: u8) -> PersonaLodTier {
    match rank {
        0 => PersonaLodTier::HeroLod0,
        1 => PersonaLodTier::NearLod1,
        2 => PersonaLodTier::CrowdLod2,
        _ => PersonaLodTier::ImpostorLod3,
    }
}

/// Low-discrepancy R2 quasirandom blue-noise sample in `[0.0, 1.0)`, matching
/// Foreplay's WGSL foliage/crowd stochastic LOD dither convention.
#[inline]
#[must_use]
pub fn r2_blue_noise(px_x: u32, px_y: u32) -> f32 {
    let v = (px_x as f32) * 0.754_877_7 + (px_y as f32) * 0.569_840_3;
    v - v.floor()
}

/// Blue-noise stochastic LOD cross-fade predicate driven by `blend_t ∈ [0.0, 1.0]`.
///
/// Returns `true` when pixel `(px_x, px_y)` should select `secondary_tier`,
/// and `false` when it should select `primary_tier`.
#[inline]
#[must_use]
pub fn blue_noise_lod_transition(px_x: u32, px_y: u32, blend_t: f32) -> bool {
    let t = blend_t.clamp(0.0, 1.0);
    if t <= 0.0 {
        return false;
    }
    if t >= 1.0 {
        return true;
    }
    t > r2_blue_noise(px_x, px_y)
}

/// Continuous stochastic cross-fade blend state between two adjacent LOD tiers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrowdLodBlend {
    /// Primary (finer) tier active at `blend_t == 0.0`.
    pub primary_tier: PersonaLodTier,
    /// Optional adjacent (coarser) tier blended in as `blend_t` rises toward `1.0`.
    pub secondary_tier: Option<PersonaLodTier>,
    /// Cross-fade factor in `[0.0, 1.0]` driving [`blue_noise_lod_transition`].
    pub blend_t: f32,
}

impl CrowdLodBlend {
    /// Returns `(primary_tier, secondary_tier, blend_t)` for compact tuple destructuring.
    #[inline]
    #[must_use]
    pub const fn as_tuple(self) -> (PersonaLodTier, Option<PersonaLodTier>, f32) {
        (self.primary_tier, self.secondary_tier, self.blend_t)
    }

    /// Returns the continuous per-tier coverage weights `[hero, near, crowd, impostor]`,
    /// summing to `1.0` everywhere.
    #[inline]
    #[must_use]
    pub fn tier_weights(self) -> [f32; 4] {
        let mut weights = [0.0_f32; 4];
        match self.secondary_tier {
            Some(sec) => {
                let t = self.blend_t.clamp(0.0, 1.0);
                weights[lod_tier_rank(self.primary_tier) as usize] += 1.0 - t;
                weights[lod_tier_rank(sec) as usize] += t;
            }
            None => {
                weights[lod_tier_rank(self.primary_tier) as usize] = 1.0;
            }
        }
        weights
    }

    /// Evaluates the pixel-level stochastic tier selection using [`blue_noise_lod_transition`].
    #[inline]
    #[must_use]
    pub fn sample_pixel_tier(self, px_x: u32, px_y: u32) -> PersonaLodTier {
        match self.secondary_tier {
            Some(sec) if blue_noise_lod_transition(px_x, px_y, self.blend_t) => sec,
            _ => self.primary_tier,
        }
    }
}

/// Attention and camera-motion masking context (`#1056` Wild Idea #3).
///
/// Encodes *"Swap a person between near and far only while nobody can see it:
/// behind a corner, a blink, a turn of the camera"*, with an emergency margin so
/// a still-camera walk-in still commits before a person gets uncomfortably close.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SwapMaskContext {
    /// Camera angular turn speed in radians per second (`>= 0.45 rad/s` masks swaps).
    pub camera_angular_speed_rad_s: f32,
    /// `true` when the person is frustum-culled, behind a wall/corner, or occluded.
    pub is_occluded_or_offscreen: bool,
    /// `true` while a viewer / cinematic blink hides the swap.
    pub viewer_blink_active: bool,
    /// Distance (meters) past the hysteresis boundary after which a discrete swap
    /// is forced even on a still, visible camera.
    pub forced_emergency_margin_m: f32,
}

impl Default for SwapMaskContext {
    fn default() -> Self {
        Self {
            camera_angular_speed_rad_s: 0.0,
            is_occluded_or_offscreen: false,
            viewer_blink_active: false,
            forced_emergency_margin_m: DEFAULT_FORCED_EMERGENCY_MARGIN_M,
        }
    }
}

/// Why a discrete LOD tier swap was immediately permitted by [`SwapMaskContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SwapMaskReason {
    /// Person is offscreen, frustum-culled, or occluded behind a corner/obstacle.
    OccludedOrOffscreen,
    /// Viewer or cinematic blink window hides the swap.
    ViewerBlink,
    /// Camera angular velocity meets or exceeds the motion-mask threshold.
    FastCameraTurn,
    /// Person moved past the emergency safety margin (or skipped multiple tiers).
    EmergencyMargin,
}

/// Outcome of the attention/camera-motion swap gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SwapDecision {
    /// Hysteresis kept the person in their current tier; no discrete swap needed.
    NoSwapNeeded,
    /// Discrete tier swap is permitted immediately for the given masking reason.
    Allowed(SwapMaskReason),
    /// Camera is still and person is visible within the emergency margin; defer the
    /// discrete swap while smoothly cross-fading.
    DeferredCrossfade,
}

impl SwapDecision {
    /// Returns `true` when a discrete tier commit is allowed right now.
    #[inline]
    #[must_use]
    pub const fn is_allowed(self) -> bool {
        matches!(self, Self::Allowed(_))
    }

    /// Returns `true` when a desired swap is currently deferred behind cross-fade.
    #[inline]
    #[must_use]
    pub const fn is_deferred(self) -> bool {
        matches!(self, Self::DeferredCrossfade)
    }
}

/// Full per-frame LOD evaluation result combining hysteresis, cross-fade, and swap masking.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrowdLodStep {
    /// Committed discrete tier after hysteresis and the swap-mask gate.
    pub active_tier: PersonaLodTier,
    /// Hysteresis-stabilized desired tier before the swap-mask gate.
    pub target_tier: PersonaLodTier,
    /// Continuous cross-fade blend driving [`blue_noise_lod_transition`].
    pub blend: CrowdLodBlend,
    /// Swap-mask decision explaining whether a tier change committed or deferred.
    pub swap_decision: SwapDecision,
}

/// Shared 10,000-person crowd LOD policy with hysteresis, stochastic cross-fade,
/// and camera-motion/attention-masked discrete tier swaps.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrowdLodPolicy {
    /// Distance and screen-height thresholds for the four LOD tiers.
    pub thresholds: CrowdLodThresholds,
    /// Minimum half-margin (meters) around each boundary to suppress thrashing.
    pub hysteresis_m: f32,
    /// Proportional half-margin (`±10%` default) scaled by each boundary distance.
    pub hysteresis_ratio: f32,
    /// Total width (meters) of each stochastic cross-fade band (`4.0 m` default).
    pub crossfade_width_m: f32,
    /// Camera angular turn speed (rad/s) that masks discrete swaps (`0.45 rad/s` default).
    pub turn_mask_rad_s: f32,
}

impl Default for CrowdLodPolicy {
    fn default() -> Self {
        Self {
            thresholds: CrowdLodThresholds::default(),
            hysteresis_m: 2.0,
            hysteresis_ratio: 0.10,
            crossfade_width_m: 4.0,
            turn_mask_rad_s: DEFAULT_TURN_MASK_RAD_S,
        }
    }
}

impl CrowdLodPolicy {
    /// Computes the effective half-hysteresis margin (meters) around boundary `lower_tier_rank`
    /// (`0` = Hero/Near, `1` = Near/Crowd, `2` = Crowd/Impostor), clamped so adjacent bands
    /// never overlap.
    #[inline]
    #[must_use]
    pub fn boundary_hysteresis_m(&self, lower_tier_rank: u8) -> f32 {
        let base_h = self.hysteresis_m.max(0.0);
        let ratio_h = self.hysteresis_ratio.max(0.0);
        if base_h == 0.0 && ratio_h == 0.0 {
            return 0.0;
        }
        let b = self.thresholds.boundary_distance(lower_tier_rank);
        let raw = base_h.max(b * ratio_h);
        // Keep hysteresis strictly less than 40% of the adjacent tier span so bands never collide.
        let max_safe = match lower_tier_rank {
            0 => (self.thresholds.hero_max_m * 0.4)
                .min((self.thresholds.near_max_m - self.thresholds.hero_max_m) * 0.4),
            1 => ((self.thresholds.near_max_m - self.thresholds.hero_max_m) * 0.4)
                .min((self.thresholds.crowd_max_m - self.thresholds.near_max_m) * 0.4),
            _ => (self.thresholds.crowd_max_m - self.thresholds.near_max_m) * 0.4,
        };
        raw.min(max_safe.max(0.0))
    }

    /// Evaluates the stateless continuous stochastic cross-fade band at `distance_m`.
    ///
    /// Returns `(primary_tier, secondary_tier, blend_t)` where `blend_t ∈ [0.0, 1.0]`
    /// sweeps continuously across each `crossfade_width_m` transition zone so nobody
    /// pops during a `100 m -> 1 m` walk-in.
    #[inline]
    #[must_use]
    pub fn evaluate_crossfade(&self, distance_m: f32) -> CrowdLodBlend {
        let d = distance_m.max(0.0);
        let half = (self.crossfade_width_m * 0.5).max(0.0);

        if half <= 1e-4 {
            return CrowdLodBlend {
                primary_tier: self.thresholds.classify_distance(d),
                secondary_tier: None,
                blend_t: 0.0,
            };
        }

        let b0 = self.thresholds.hero_max_m;
        let b1 = self.thresholds.near_max_m;
        let b2 = self.thresholds.crowd_max_m;

        // Clamp each half-band so adjacent cross-fade bands never overlap.
        let h0 = half.min((b0 * 0.45).min((b1 - b0) * 0.45)).max(1e-4);
        let h1 = half.min(((b1 - b0) * 0.45).min((b2 - b1) * 0.45)).max(1e-4);
        let h2 = half.min((b2 - b1) * 0.45).max(1e-4);

        if d <= b0 - h0 {
            CrowdLodBlend {
                primary_tier: PersonaLodTier::HeroLod0,
                secondary_tier: None,
                blend_t: 0.0,
            }
        } else if d < b0 + h0 {
            CrowdLodBlend {
                primary_tier: PersonaLodTier::HeroLod0,
                secondary_tier: Some(PersonaLodTier::NearLod1),
                blend_t: ((d - (b0 - h0)) / (2.0 * h0)).clamp(0.0, 1.0),
            }
        } else if d <= b1 - h1 {
            CrowdLodBlend {
                primary_tier: PersonaLodTier::NearLod1,
                secondary_tier: None,
                blend_t: 0.0,
            }
        } else if d < b1 + h1 {
            CrowdLodBlend {
                primary_tier: PersonaLodTier::NearLod1,
                secondary_tier: Some(PersonaLodTier::CrowdLod2),
                blend_t: ((d - (b1 - h1)) / (2.0 * h1)).clamp(0.0, 1.0),
            }
        } else if d <= b2 - h2 {
            CrowdLodBlend {
                primary_tier: PersonaLodTier::CrowdLod2,
                secondary_tier: None,
                blend_t: 0.0,
            }
        } else if d < b2 + h2 {
            CrowdLodBlend {
                primary_tier: PersonaLodTier::CrowdLod2,
                secondary_tier: Some(PersonaLodTier::ImpostorLod3),
                blend_t: ((d - (b2 - h2)) / (2.0 * h2)).clamp(0.0, 1.0),
            }
        } else {
            CrowdLodBlend {
                primary_tier: PersonaLodTier::ImpostorLod3,
                secondary_tier: None,
                blend_t: 0.0,
            }
        }
    }

    /// Convenience tuple view of [`Self::evaluate_crossfade`].
    #[inline]
    #[must_use]
    pub fn evaluate_crossfade_tuple(
        &self,
        distance_m: f32,
    ) -> (PersonaLodTier, Option<PersonaLodTier>, f32) {
        self.evaluate_crossfade(distance_m).as_tuple()
    }

    /// Evaluates the hysteresis-stabilized target tier given `current_tier` and `distance_m`.
    ///
    /// Coarsening across boundary `B` requires `distance_m >= B + margin`;
    /// refining across boundary `B` requires `distance_m <= B - margin`.
    #[inline]
    #[must_use]
    pub fn classify_with_hysteresis(
        &self,
        current_tier: PersonaLodTier,
        distance_m: f32,
    ) -> PersonaLodTier {
        let d = distance_m.max(0.0);
        let mut rank = lod_tier_rank(current_tier);

        // Step coarser while past boundary + hysteresis.
        while rank < 3 {
            let b = self.thresholds.boundary_distance(rank);
            let h = self.boundary_hysteresis_m(rank);
            if d >= b + h {
                rank += 1;
            } else {
                break;
            }
        }

        // Step finer while inside boundary - hysteresis.
        while rank > 0 {
            let b = self.thresholds.boundary_distance(rank - 1);
            let h = self.boundary_hysteresis_m(rank - 1);
            if d <= b - h {
                rank -= 1;
            } else {
                break;
            }
        }

        lod_tier_from_rank(rank)
    }

    /// Evaluates whether a discrete swap from `current_tier` to `target_tier` at `distance_m`
    /// should commit immediately or defer behind cross-fade under `ctx`.
    #[inline]
    #[must_use]
    pub fn evaluate_swap_gate(
        &self,
        current_tier: PersonaLodTier,
        target_tier: PersonaLodTier,
        distance_m: f32,
        ctx: SwapMaskContext,
    ) -> SwapDecision {
        if current_tier == target_tier {
            return SwapDecision::NoSwapNeeded;
        }
        if ctx.is_occluded_or_offscreen {
            return SwapDecision::Allowed(SwapMaskReason::OccludedOrOffscreen);
        }
        if ctx.viewer_blink_active {
            return SwapDecision::Allowed(SwapMaskReason::ViewerBlink);
        }
        if ctx.camera_angular_speed_rad_s.abs() >= self.turn_mask_rad_s {
            return SwapDecision::Allowed(SwapMaskReason::FastCameraTurn);
        }

        let cur_rank = lod_tier_rank(current_tier);
        let tgt_rank = lod_tier_rank(target_tier);

        // Multi-tier teleports always commit immediately.
        if cur_rank.abs_diff(tgt_rank) > 1 {
            return SwapDecision::Allowed(SwapMaskReason::EmergencyMargin);
        }

        let emergency = ctx.forced_emergency_margin_m.max(0.0);
        let d = distance_m.max(0.0);
        let overshoot = if tgt_rank > cur_rank {
            // Coarsening across boundary `cur_rank`.
            let trigger = self.thresholds.boundary_distance(cur_rank)
                + self.boundary_hysteresis_m(cur_rank);
            d - trigger
        } else {
            // Refining across boundary `tgt_rank`.
            let trigger = self.thresholds.boundary_distance(tgt_rank)
                - self.boundary_hysteresis_m(tgt_rank);
            trigger - d
        };

        if overshoot >= emergency {
            SwapDecision::Allowed(SwapMaskReason::EmergencyMargin)
        } else {
            SwapDecision::DeferredCrossfade
        }
    }

    /// Runs the full per-frame LOD step: hysteresis stabilization, continuous cross-fade
    /// computation, and attention/camera-motion swap gating. Zero allocations.
    #[inline]
    #[must_use]
    pub fn evaluate_step(
        &self,
        current_tier: PersonaLodTier,
        distance_m: f32,
        ctx: SwapMaskContext,
    ) -> CrowdLodStep {
        let target_tier = self.classify_with_hysteresis(current_tier, distance_m);
        let swap_decision = self.evaluate_swap_gate(current_tier, target_tier, distance_m, ctx);
        let active_tier = if swap_decision.is_allowed() {
            target_tier
        } else {
            current_tier
        };
        let blend = self.evaluate_crossfade(distance_m);

        CrowdLodStep {
            active_tier,
            target_tier,
            blend,
            swap_decision,
        }
    }

    /// Runs [`Self::evaluate_step`] using projected effective distance for a person of
    /// `person_height_m` under camera vertical FOV `vfov_rad`.
    #[inline]
    #[must_use]
    pub fn evaluate_step_projected(
        &self,
        current_tier: PersonaLodTier,
        distance_m: f32,
        person_height_m: f32,
        vfov_rad: f32,
        ctx: SwapMaskContext,
    ) -> CrowdLodStep {
        let eff_dist =
            CrowdLodThresholds::effective_distance_m(distance_m, person_height_m, vfov_rad);
        self.evaluate_step(current_tier, eff_dist, ctx)
    }
}

/// Live tier distribution counts across a crowd snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CrowdTierCounts {
    /// People in [`PersonaLodTier::HeroLod0`].
    pub hero: usize,
    /// People in [`PersonaLodTier::NearLod1`].
    pub near: usize,
    /// People in [`PersonaLodTier::CrowdLod2`].
    pub crowd: usize,
    /// People in [`PersonaLodTier::ImpostorLod3`].
    pub impostor: usize,
    /// Total people counted (`hero + near + crowd + impostor`).
    pub total: usize,
}

impl CrowdTierCounts {
    /// Creates an empty zeroed counter.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            hero: 0,
            near: 0,
            crowd: 0,
            impostor: 0,
            total: 0,
        }
    }

    /// Increments the bucket for `tier` and `total`.
    #[inline]
    pub fn record(&mut self, tier: PersonaLodTier) {
        match tier {
            PersonaLodTier::HeroLod0 => self.hero += 1,
            PersonaLodTier::NearLod1 => self.near += 1,
            PersonaLodTier::CrowdLod2 => self.crowd += 1,
            PersonaLodTier::ImpostorLod3 => self.impostor += 1,
        }
        self.total += 1;
    }

    /// Returns `true` iff the four tier counts sum to `total`.
    #[inline]
    #[must_use]
    pub const fn is_consistent(&self) -> bool {
        self.hero + self.near + self.crowd + self.impostor == self.total
    }
}

/// Deterministic per-person crowd descriptor backed by a real [`GENNY`] identity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrowdPersonDescriptor {
    /// Stable person index `0..N` (`0` is the hero at `(0, 0, 0)`).
    pub person_id: u32,
    /// World-space standing position `[x, y, z]` in meters on the town square (`y = 0.0`).
    pub position: [f32; 3],
    /// Facing yaw in radians (`0.0` faces `+Z` toward the walk-in camera).
    pub yaw_rad: f32,
    /// Index into [`GENNY`] (`0..GENNY.len()`).
    pub cast_index: u16,
    /// Coarse silhouette archetype bucket (`0..CROWD_ARCHETYPE_COUNT`) for instancing/impostors.
    pub archetype_id: u16,
    /// Motion cycle ID (`0=idle-shift`, `1=stroll`, `2=brisk-walk`, `3=conversing-sway`).
    pub gait_cycle_id: u8,
    /// Initial gait phase in `[0.0, 1.0)` so nobody marches in lockstep.
    pub gait_phase: f32,
    /// Playback speed multiplier in `[0.75, 1.35]`.
    pub gait_speed: f32,
    /// Standing height multiplier relative to `1.72 m`.
    pub height_scale: f32,
    /// Body width/build multiplier derived from the identity's BMI.
    pub width_scale: f32,
    /// Linear-RGB skin albedo tint matching the `GENNY` identity's `skin_tone`.
    pub skin_tint: [f32; 3],
    /// Linear-RGB hair color matching the `GENNY` identity's `hair_colour`.
    pub hair_tint: [f32; 3],
    /// Linear-RGB upper garment color matching the `GENNY` identity's `top`.
    pub cloth_tint: [f32; 3],
}

impl CrowdPersonDescriptor {
    /// Returns the real [`CastMember`] in [`GENNY`] backing this person.
    #[inline]
    #[must_use]
    pub fn cast_member(&self) -> &'static CastMember {
        &GENNY[(self.cast_index as usize) % GENNY.len()]
    }

    /// Standing height in meters (`height_scale * DEFAULT_REFERENCE_HEIGHT_M`).
    #[inline]
    #[must_use]
    pub fn height_m(&self) -> f32 {
        self.height_scale * DEFAULT_REFERENCE_HEIGHT_M
    }

    /// Euclidean 3D distance in meters from `camera_pos`.
    #[inline]
    #[must_use]
    pub fn distance_to(&self, camera_pos: [f32; 3]) -> f32 {
        let dx = self.position[0] - camera_pos[0];
        let dy = self.position[1] - camera_pos[1];
        let dz = self.position[2] - camera_pos[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

/// Deterministic sunlit town-square crowd layout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrowdPopulationLayout {
    /// Deterministic seed used to generate this layout.
    pub seed: u64,
    /// Generated crowd descriptors (`people[0]` is always the hero at `(0, 0, 0)` when non-empty).
    pub people: Vec<CrowdPersonDescriptor>,
    /// Guaranteed minimum pairwise separation (meters).
    pub min_separation_m: f32,
    /// Maximum absolute `X` or `Z` extent (meters) of the generated square.
    pub square_half_extent_m: f32,
    /// Half-width (meters) of the clear `+Z` walk-in sightline corridor.
    pub corridor_half_width_m: f32,
}

impl CrowdPopulationLayout {
    /// Number of people in the layout.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.people.len()
    }

    /// Returns `true` if the layout contains zero people.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.people.is_empty()
    }

    /// Returns the hero person standing at `(0, 0, 0)` facing `+Z`, if non-empty.
    #[inline]
    #[must_use]
    pub fn hero(&self) -> Option<&CrowdPersonDescriptor> {
        self.people.first()
    }

    /// Classifies every person by distance from `camera_pos` and aggregates [`CrowdTierCounts`].
    #[must_use]
    pub fn count_tiers_from(
        &self,
        camera_pos: [f32; 3],
        policy: &CrowdLodPolicy,
    ) -> CrowdTierCounts {
        let mut counts = CrowdTierCounts::new();
        for person in &self.people {
            let tier = policy
                .thresholds
                .classify_distance(person.distance_to(camera_pos));
            counts.record(tier);
        }
        counts
    }

    /// Classifies every person using projected screen height from `camera_pos` and `vfov_rad`.
    #[must_use]
    pub fn count_tiers_projected(
        &self,
        camera_pos: [f32; 3],
        vfov_rad: f32,
        policy: &CrowdLodPolicy,
    ) -> CrowdTierCounts {
        let mut counts = CrowdTierCounts::new();
        for person in &self.people {
            let tier = policy.thresholds.classify_projected(
                person.distance_to(camera_pos),
                person.height_m(),
                vfov_rad,
            );
            counts.record(tier);
        }
        counts
    }
}

/// Converts a `CastMember::skin_tone` (`0.0` very fair .. `1.0` very deep) into
/// linear-sRGB skin albedo matching `foreplay_people::Person::skin_albedo` so
/// LOD0..LOD3 share identical base skin color across cross-fades.
#[inline]
#[must_use]
pub fn skin_tint_from_tone(skin_tone: f32) -> [f32; 3] {
    let t = skin_tone.clamp(0.0, 1.0);
    let fair = [0.80_f32, 0.58, 0.48];
    let mid = [0.55_f32, 0.36, 0.25];
    let deep = [0.18_f32, 0.10, 0.065];
    let (a, b, s) = if t < 0.5 {
        (fair, mid, t * 2.0)
    } else {
        (mid, deep, (t - 0.5) * 2.0)
    };
    [
        a[0] + (b[0] - a[0]) * s,
        a[1] + (b[1] - a[1]) * s,
        a[2] + (b[2] - a[2]) * s,
    ]
}

/// Derives `(height_scale, width_scale)` from a real [`CastMember`]'s height and BMI.
#[inline]
#[must_use]
pub fn cast_body_scales(member: &CastMember) -> (f32, f32) {
    let default_height = if member.man { 1.79 } else { 1.68 };
    let height_m = if member.groom.tall > 0.0 {
        member.groom.tall
    } else {
        default_height
    };
    let usual_bmi = if member.man {
        77.0 / (1.79 * 1.79)
    } else {
        59.0 / (1.68 * 1.68)
    };
    let bmi = if member.groom.build > 0.0 {
        member.groom.build
    } else {
        usual_bmi
    };

    let height_scale = (height_m / DEFAULT_REFERENCE_HEIGHT_M).clamp(0.82, 1.18);
    let width_scale = (bmi / 22.0).sqrt().clamp(0.85, 1.32);
    (height_scale, width_scale)
}

/// Maps a [`CastMember`] to its deterministic coarse silhouette archetype bucket
/// (`0..CROWD_ARCHETYPE_COUNT`), grouping sex, hair silhouette class, and build.
#[inline]
#[must_use]
pub fn archetype_id_for_cast(member: &CastMember) -> u16 {
    let sex_bit: u16 = u16::from(member.man);
    let hair_class: u16 = match member.hair {
        HairStyle::None | HairStyle::Buzz => 0,
        HairStyle::Short | HairStyle::Bob => 1,
        HairStyle::Long | HairStyle::LongWavy | HairStyle::Coily => 2,
        HairStyle::Cut(cut) => {
            if cut.is_long() {
                2
            } else {
                1
            }
        }
    };
    let usual_bmi = if member.man {
        77.0 / (1.79 * 1.79)
    } else {
        59.0 / (1.68 * 1.68)
    };
    let bmi = if member.groom.build > 0.0 {
        member.groom.build
    } else {
        usual_bmi
    };
    let build_class: u16 = u16::from(bmi >= 22.5);
    (sex_bit * 6 + hair_class * 2 + build_class) % CROWD_ARCHETYPE_COUNT
}

#[inline]
fn clamp_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        rgb[0].clamp(0.0, 1.0),
        rgb[1].clamp(0.0, 1.0),
        rgb[2].clamp(0.0, 1.0),
    ]
}

/// Fast deterministic SplitMix64 PRNG (zero allocations, zero external deps).
#[derive(Debug, Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

#[inline]
fn hash_cell(gx: i32, gz: i32, seed: u64) -> u64 {
    let packed = ((gx as i64 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))
        ^ ((gz as i64 as u64).rotate_left(31).wrapping_mul(0xA5A3_564E_27F8_862D))
        ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut rng = SplitMix64::new(packed);
    rng.next_u64()
}

/// Deterministic, reproducible placement of `count` people (`8, 16, 64, 256, 1_024, 10_000`, ...)
/// on a sunlit town square.
///
/// Guarantees:
/// - Person `0` is a finished hero standing at `(0.0, 0.0, 0.0)` facing `+Z` (`yaw_rad = 0.0`).
/// - A clear walk-in sightline corridor (`|x| < 2.6 m`, `z ∈ (0.0, 108.0]`) remains open
///   for unobstructed `100 m -> 1 m` camera approaches.
/// - Every pair of people is separated by at least `1.30 m` (`>= 1.15 m` min separation),
///   enforced geometrically by hexagonal staggered rows (`dx = 2.15 m`, `dz = 1.86 m`, odd
///   rows offset `+0.5 * dx`) with isotropic circular disk hash jitter (`radius = 0.42 m`).
/// - Identities cycle deterministically across shuffled blocks of all 82 [`GENNY`] cast
///   members so every `GENNY` identity appears whenever `count >= 82`.
#[must_use]
pub fn generate_square_population(count: usize, seed: u64) -> CrowdPopulationLayout {
    const HEX_DX_M: f32 = 2.15;
    const HEX_DZ_M: f32 = 1.86;
    // Isotropic circular disk jitter (radius 0.42 m) guarantees worst-case pairwise spacing
    // `min(dx, hypot(0.5*dx, dz)) - 2 * 0.42 = 2.1483 - 0.84 = 1.3083 m >= 1.15 m` everywhere.
    const JITTER_RADIUS_M: f32 = 0.42;
    const CORRIDOR_HALF_W: f32 = DEFAULT_WALKIN_CORRIDOR_HALF_WIDTH_M;
    const CORRIDOR_MAX_Z: f32 = 108.0;

    if count == 0 {
        return CrowdPopulationLayout {
            seed,
            people: Vec::new(),
            min_separation_m: DEFAULT_MIN_SEPARATION_M,
            square_half_extent_m: 0.0,
            corridor_half_width_m: CORRIDOR_HALF_W,
        };
    }

    let cast_len = GENNY.len();
    let mut cast_order: Vec<u16> = (0..cast_len as u16).collect();
    let mut rng = SplitMix64::new(seed ^ 0x517C_C1B7_2722_0A95);
    // Deterministic Fisher-Yates shuffle of the 82 GENNY identities.
    for i in (1..cast_len).rev() {
        let j = rng.next_usize(i + 1);
        cast_order.swap(i, j);
    }

    let make_person = |person_id: u32,
                       position: [f32; 3],
                       yaw_rad: f32,
                       cast_index: u16,
                       gait_cycle_id: u8,
                       gait_phase: f32,
                       gait_speed: f32|
     -> CrowdPersonDescriptor {
        let member = &GENNY[cast_index as usize];
        let (height_scale, width_scale) = cast_body_scales(member);
        CrowdPersonDescriptor {
            person_id,
            position,
            yaw_rad,
            cast_index,
            archetype_id: archetype_id_for_cast(member),
            gait_cycle_id,
            gait_phase,
            gait_speed,
            height_scale,
            width_scale,
            skin_tint: skin_tint_from_tone(member.skin_tone),
            hair_tint: clamp_rgb(member.hair_colour),
            cloth_tint: clamp_rgb(member.top),
        }
    };

    let mut people = Vec::with_capacity(count);

    // Person 0: Hero standing at (0, 0, 0) facing +Z toward the walk-in camera.
    let hero_cast = cast_order[0];
    people.push(make_person(
        0,
        [0.0, 0.0, 0.0],
        0.0,
        hero_cast,
        GAIT_IDLE_SHIFT,
        0.0,
        1.0,
    ));

    if count == 1 {
        return CrowdPopulationLayout {
            seed,
            people,
            min_separation_m: DEFAULT_MIN_SEPARATION_M,
            square_half_extent_m: 0.0,
            corridor_half_width_m: CORRIDOR_HALF_W,
        };
    }

    let needed = count - 1;
    // Estimate hex row radius so the first pass comfortably covers `needed` after corridor exclusion.
    let mut radius_rows = (((needed as f32) / 2.55).sqrt().ceil() as i32 + 4).max(4);
    // Rotate the hex lattice by 19 deg so none of its 3 symmetry axes align with the +Z camera,
    // eliminating perspective "cornfield rows" while preserving exact pairwise hex spacing.
    const LATTICE_ROT_RAD: f32 = 19.0 * PI / 180.0;
    let (rot_sin, rot_cos) = LATTICE_ROT_RAD.sin_cos();

    // Collect valid jittered hex-lattice candidates ordered organically by perturbed plaza distance.
    let mut candidates: Vec<(f32, [f32; 3], u64)> = Vec::with_capacity(needed + needed / 3 + 32);

    loop {
        candidates.clear();
        let max_r_f = (radius_rows as f32) * HEX_DZ_M;
        let max_r_sq = max_r_f * max_r_f;
        let radius_cols = ((max_r_f * 1.18) / HEX_DX_M).ceil() as i32 + 2;

        for gz in -radius_rows..=radius_rows {
            let row_offset_x = if (gz & 1) != 0 { 0.5 * HEX_DX_M } else { 0.0 };
            let base_z = (gz as f32) * HEX_DZ_M;
            for gx in -radius_cols..=radius_cols {
                if gx == 0 && gz == 0 {
                    continue;
                }
                let h = hash_cell(gx, gz, seed);
                let mut cell_rng = SplitMix64::new(h);
                // Isotropic circular disk jitter within `JITTER_RADIUS_M`, biased gently away
                // from 0 so the crowd breaks into organic social pockets while guaranteeing >= 1.30 m spacing.
                let angle = cell_rng.next_f32() * TAU;
                let r_jit = JITTER_RADIUS_M * (0.35 + 0.65 * cell_rng.next_f32());
                let (sin_a, cos_a) = angle.sin_cos();
                let lx = (gx as f32) * HEX_DX_M + row_offset_x + cos_a * r_jit;
                let lz = base_z + sin_a * r_jit;
                let x = lx * rot_cos - lz * rot_sin;
                let z = lx * rot_sin + lz * rot_cos;

                // Keep a clean sightline corridor along +Z in front of the hero for the 100 m -> 1 m walk-in.
                if x.abs() < CORRIDOR_HALF_W && z > 0.0 && z <= CORRIDOR_MAX_Z {
                    continue;
                }

                // Softly rounded-square plaza distance with subtle organic edge variation.
                let r_sq = x * x + z * z;
                let cheb = x.abs().max(z.abs());
                let blended_sq = 0.72 * r_sq + 0.28 * cheb * cheb;
                if blended_sq > max_r_sq * 1.12 {
                    continue;
                }

                // Organic plaza clustering score: favors natural social pockets without breaking min spacing.
                let cluster_wave = (x * 0.17).sin() * (z * 0.17).cos();
                let jitter_score = (cell_rng.next_f32() - 0.5) * 14.0 + cluster_wave * 9.0;
                let sort_key = blended_sq.sqrt() + jitter_score;
                candidates.push((sort_key, [x, 0.0, z], cell_rng.next_u64()));
            }
        }

        if candidates.len() >= needed {
            break;
        }
        radius_rows = (radius_rows * 5 / 4).max(radius_rows + 4);
    }

    // Partial selection + deterministic tie-break so ordering is bit-exact and O(N).
    if candidates.len() > needed {
        candidates.select_nth_unstable_by(needed, |a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2))
        });
        candidates.truncate(needed);
    }
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));

    let mut max_extent = 0.0_f32;
    let mut block_order = cast_order;

    for (idx, &(_, pos, cell_seed)) in candidates.iter().enumerate() {
        let person_id = (idx + 1) as u32;
        let slot_in_block = (person_id as usize) % cast_len;
        if slot_in_block == 0 {
            // Re-shuffle each fresh block of 82 so every block contains all 82 GENNY identities
            // without repeating identical neighbor sequences.
            for i in (1..cast_len).rev() {
                let j = rng.next_usize(i + 1);
                block_order.swap(i, j);
            }
        }
        let cast_index = block_order[slot_in_block];

        let mut p_rng = SplitMix64::new(cell_seed ^ (person_id as u64).wrapping_mul(0x9E37_79B9));
        let gait_roll = p_rng.next_f32();
        let gait_cycle_id = if gait_roll < 0.30 {
            GAIT_IDLE_SHIFT
        } else if gait_roll < 0.60 {
            GAIT_STROLL
        } else if gait_roll < 0.75 {
            GAIT_BRISK_WALK
        } else {
            GAIT_CONVERSING_SWAY
        };
        let gait_phase = p_rng.next_f32();
        let gait_speed = 0.75 + p_rng.next_f32() * 0.60;
        let yaw_rad = p_rng.next_f32() * TAU - PI;

        max_extent = max_extent.max(pos[0].abs()).max(pos[2].abs());

        people.push(make_person(
            person_id,
            pos,
            yaw_rad,
            cast_index,
            gait_cycle_id,
            gait_phase,
            gait_speed,
        ));
    }

    let hex_lattice_min = HEX_DX_M.min((0.5 * HEX_DX_M).hypot(HEX_DZ_M));
    CrowdPopulationLayout {
        seed,
        people,
        min_separation_m: hex_lattice_min - 2.0 * JITTER_RADIUS_M,
        square_half_extent_m: max_extent,
        corridor_half_width_m: CORRIDOR_HALF_W,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::time::Instant;

    /// Exact minimum pairwise XZ distance via spatial hashing (O(N) even at N = 10,000).
    fn exact_min_separation_m(people: &[CrowdPersonDescriptor], cell_size: f32) -> f32 {
        let inv = 1.0 / cell_size;
        let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(people.len());
        for (i, p) in people.iter().enumerate() {
            let cx = (p.position[0] * inv).floor() as i32;
            let cz = (p.position[2] * inv).floor() as i32;
            grid.entry((cx, cz)).or_default().push(i);
        }

        let mut min_d_sq = f32::INFINITY;
        for (i, p) in people.iter().enumerate() {
            let cx = (p.position[0] * inv).floor() as i32;
            let cz = (p.position[2] * inv).floor() as i32;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cz + dz)) {
                        for &j in bucket {
                            if j <= i {
                                continue;
                            }
                            let q = &people[j];
                            let ddx = p.position[0] - q.position[0];
                            let ddz = p.position[2] - q.position[2];
                            let d_sq = ddx * ddx + ddz * ddz;
                            if d_sq < min_d_sq {
                                min_d_sq = d_sq;
                            }
                        }
                    }
                }
            }
        }
        min_d_sq.sqrt()
    }

    #[test]
    fn deterministic_reproducibility_and_seed_variation() {
        for &n in &[8usize, 16, 64, 256, 1_024] {
            let a = generate_square_population(n, 0x1056_C0DE);
            let b = generate_square_population(n, 0x1056_C0DE);
            assert_eq!(a, b, "same seed must yield bit-exact layout for N={n}");
            assert_eq!(a.len(), n);

            let c = generate_square_population(n, 0x1056_C0DF);
            assert_ne!(a.people, c.people, "different seed must vary layout for N={n}");
        }
    }

    #[test]
    fn ten_thousand_people_layout_speed_spacing_corridor_and_full_genny_cast() {
        let t0 = Instant::now();
        let layout = generate_square_population(10_000, 1056);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("crowd_lod: N=10_000 generated in {elapsed_ms:.3} ms");

        assert_eq!(layout.len(), 10_000);
        assert!(
            elapsed_ms < 20.0,
            "N=10_000 generation took {elapsed_ms:.3} ms (budget < 20 ms)"
        );

        // Hero stands at (0, 0, 0) facing +Z camera.
        let hero = layout.hero().expect("hero must exist");
        assert_eq!(hero.person_id, 0);
        assert_eq!(hero.position, [0.0, 0.0, 0.0]);
        assert_eq!(hero.yaw_rad, 0.0);

        let mut seen_cast = [0usize; 82];
        assert_eq!(GENNY.len(), 82);

        for (idx, p) in layout.people.iter().enumerate() {
            assert_eq!(p.person_id as usize, idx);
            assert!(p.position.iter().all(|v| v.is_finite()));
            assert!(p.yaw_rad.is_finite() && p.yaw_rad >= -PI && p.yaw_rad <= PI);
            assert!(p.gait_cycle_id <= GAIT_CONVERSING_SWAY);
            assert!(p.gait_phase.is_finite() && (0.0..1.0).contains(&p.gait_phase));
            assert!(p.gait_speed.is_finite() && (0.75..=1.35).contains(&p.gait_speed));
            assert!(p.height_scale.is_finite() && (0.82..=1.18).contains(&p.height_scale));
            assert!(p.width_scale.is_finite() && (0.85..=1.32).contains(&p.width_scale));
            assert!(p.skin_tint.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
            assert!(p.hair_tint.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
            assert!(p.cloth_tint.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
            assert!((p.cast_index as usize) < GENNY.len());
            assert!(p.archetype_id < CROWD_ARCHETYPE_COUNT);
            seen_cast[p.cast_index as usize] += 1;

            if idx > 0 {
                // Sightline corridor must remain clear for 100 m -> 1 m walk-in.
                let in_corridor = p.position[0].abs() < layout.corridor_half_width_m
                    && p.position[2] > 0.0
                    && p.position[2] <= 108.0;
                assert!(
                    !in_corridor,
                    "person {idx} at {:?} blocks walk-in corridor",
                    p.position
                );
            }
        }

        // All 82 real GENNY identities must be represented uniformly.
        for (cast_idx, &cnt) in seen_cast.iter().enumerate() {
            assert!(
                cnt >= 121,
                "GENNY cast[{cast_idx}] ({}) underrepresented: {cnt}",
                GENNY[cast_idx].name
            );
        }

        // Verify zero overlaps across all 10,000 people.
        let min_sep = exact_min_separation_m(&layout.people, 2.0);
        println!("crowd_lod: N=10_000 exact min pairwise separation = {min_sep:.4} m");
        assert!(
            min_sep >= DEFAULT_MIN_SEPARATION_M,
            "min separation {min_sep:.4} m < {DEFAULT_MIN_SEPARATION_M} m"
        );
        assert!(min_sep >= 0.9, "min separation must exceed 0.9 m");

        // All four LOD tiers should be populated from a mid-corridor camera.
        let policy = CrowdLodPolicy::default();
        let counts = layout.count_tiers_from([0.0, 1.65, 35.0], &policy);
        assert!(counts.is_consistent());
        assert_eq!(counts.total, 10_000);
        assert!(counts.hero > 0 && counts.near > 0 && counts.crowd > 0 && counts.impostor > 0);
    }

    #[test]
    fn all_82_genny_identities_present_at_exact_82_and_256() {
        for &n in &[82usize, 256] {
            let layout = generate_square_population(n, 42);
            let mut present = [false; 82];
            for p in &layout.people {
                present[p.cast_index as usize] = true;
            }
            assert!(
                present.iter().all(|&b| b),
                "all 82 GENNY identities must appear for N={n}"
            );
            let min_sep = exact_min_separation_m(&layout.people, 2.0);
            assert!(min_sep >= DEFAULT_MIN_SEPARATION_M);
        }
    }

    #[test]
    fn hysteresis_prevents_oscillation_on_jitter_around_every_boundary() {
        let policy = CrowdLodPolicy::default();
        let boundaries = [
            (
                policy.thresholds.hero_max_m,
                PersonaLodTier::HeroLod0,
                PersonaLodTier::NearLod1,
            ),
            (
                policy.thresholds.near_max_m,
                PersonaLodTier::NearLod1,
                PersonaLodTier::CrowdLod2,
            ),
            (
                policy.thresholds.crowd_max_m,
                PersonaLodTier::CrowdLod2,
                PersonaLodTier::ImpostorLod3,
            ),
        ];

        for (boundary_m, finer, coarser) in boundaries {
            let mut tier_from_finer = finer;
            let mut tier_from_coarser = coarser;

            // Oscillate ±0.8 m across 40 frames right around the boundary.
            for frame in 0..40 {
                let offset = if frame % 2 == 0 { 0.8_f32 } else { -0.8_f32 };
                let d = boundary_m + offset;
                tier_from_finer = policy.classify_with_hysteresis(tier_from_finer, d);
                tier_from_coarser = policy.classify_with_hysteresis(tier_from_coarser, d);

                assert_eq!(
                    tier_from_finer, finer,
                    "finer tier thrashed at boundary {boundary_m} m (d={d:.2} m, frame={frame})"
                );
                assert_eq!(
                    tier_from_coarser, coarser,
                    "coarser tier thrashed at boundary {boundary_m} m (d={d:.2} m, frame={frame})"
                );
            }
        }
    }

    #[test]
    fn walk_in_100m_to_1m_24_frames_transitions_smoothly_without_identity_drift() {
        let layout = generate_square_population(256, 777);
        let hero = *layout.hero().expect("hero exists");
        let hero_cast_index = hero.cast_index;
        let hero_skin = hero.skin_tint;
        let hero_hair = hero.hair_tint;
        let hero_cloth = hero.cloth_tint;

        let policy = CrowdLodPolicy::default();
        let still_visible = SwapMaskContext::default();

        let mut active_tier = PersonaLodTier::ImpostorLod3;
        let mut prev_dist = f32::INFINITY;
        let mut prev_rank = lod_tier_rank(active_tier);
        let mut visited_tiers = [false; 4];

        // 24-frame monotonic walk-in from 100 m down to 1 m.
        for frame in 0..24 {
            let alpha = (frame as f32) / 23.0;
            let dist_m = 100.0 + (1.0 - 100.0) * alpha;
            assert!(dist_m < prev_dist, "distance must decrease monotonically");
            prev_dist = dist_m;

            let step = policy.evaluate_step(active_tier, dist_m, still_visible);
            active_tier = step.active_tier;
            let rank = lod_tier_rank(active_tier);
            assert!(
                rank <= prev_rank,
                "tier rank must refine monotonically during walk-in (frame={frame}, d={dist_m:.2})"
            );
            prev_rank = rank;
            visited_tiers[rank as usize] = true;

            // Cross-fade blend_t is always normalized and weights sum to 1.0.
            assert!((0.0..=1.0).contains(&step.blend.blend_t));
            let weights = step.blend.tier_weights();
            let sum: f32 = weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "tier weights must sum to 1.0");

            // Identity/cast invariance across the entire walk-in.
            assert_eq!(hero.cast_index, hero_cast_index);
            assert_eq!(hero.skin_tint, hero_skin);
            assert_eq!(hero.hair_tint, hero_hair);
            assert_eq!(hero.cloth_tint, hero_cloth);
        }

        assert_eq!(active_tier, PersonaLodTier::HeroLod0);
        assert!(
            visited_tiers.iter().all(|&v| v),
            "walk-in must traverse all 4 tiers: {visited_tiers:?}"
        );

        // Dense continuity probe across every 0.25 m step from 100 m down to 1 m:
        // per-tier cross-fade weights must never jump by more than 0.25 / 4.0 + eps.
        let mut prev_w = policy.evaluate_crossfade(100.0).tier_weights();
        for step_idx in 1..=396 {
            let d = 100.0 - (step_idx as f32) * 0.25;
            let cur_w = policy.evaluate_crossfade(d).tier_weights();
            for k in 0..4 {
                let delta = (cur_w[k] - prev_w[k]).abs();
                assert!(
                    delta <= 0.065,
                    "non-continuous cross-fade jump {delta:.4} in tier {k} at d={d:.2} m"
                );
            }
            prev_w = cur_w;
        }
    }

    #[test]
    fn swap_mask_defers_visible_still_camera_until_masked_or_emergency() {
        let policy = CrowdLodPolicy::default();
        // Start in NearLod1 and step just inside HeroLod0 hysteresis threshold (10 - 2 = 8 m):
        // d = 7.2 m => overshoot = 0.8 m < emergency_margin (4.0 m).
        let current = PersonaLodTier::NearLod1;
        let d = 7.2_f32;

        // 1. Visible, still camera, no blink => DEFERRED while cross-fading.
        let still_ctx = SwapMaskContext {
            camera_angular_speed_rad_s: 0.10,
            is_occluded_or_offscreen: false,
            viewer_blink_active: false,
            forced_emergency_margin_m: 4.0,
        };
        let deferred = policy.evaluate_step(current, d, still_ctx);
        assert_eq!(deferred.target_tier, PersonaLodTier::HeroLod0);
        assert_eq!(deferred.active_tier, PersonaLodTier::NearLod1);
        assert_eq!(deferred.swap_decision, SwapDecision::DeferredCrossfade);
        assert!(deferred.swap_decision.is_deferred());

        // 2. Occluded / offscreen => ALLOWED immediately.
        let offscreen_step = policy.evaluate_step(
            current,
            d,
            SwapMaskContext {
                is_occluded_or_offscreen: true,
                ..still_ctx
            },
        );
        assert_eq!(offscreen_step.active_tier, PersonaLodTier::HeroLod0);
        assert_eq!(
            offscreen_step.swap_decision,
            SwapDecision::Allowed(SwapMaskReason::OccludedOrOffscreen)
        );

        // 3. Viewer blink => ALLOWED immediately.
        let blink_step = policy.evaluate_step(
            current,
            d,
            SwapMaskContext {
                viewer_blink_active: true,
                ..still_ctx
            },
        );
        assert_eq!(blink_step.active_tier, PersonaLodTier::HeroLod0);
        assert_eq!(
            blink_step.swap_decision,
            SwapDecision::Allowed(SwapMaskReason::ViewerBlink)
        );

        // 4. Fast camera turn (>= 0.45 rad/s) => ALLOWED immediately.
        let turn_step = policy.evaluate_step(
            current,
            d,
            SwapMaskContext {
                camera_angular_speed_rad_s: 0.45,
                ..still_ctx
            },
        );
        assert_eq!(turn_step.active_tier, PersonaLodTier::HeroLod0);
        assert_eq!(
            turn_step.swap_decision,
            SwapDecision::Allowed(SwapMaskReason::FastCameraTurn)
        );

        // 5. Past emergency margin (d = 3.8 m => overshoot = 4.2 m >= 4.0 m) => ALLOWED even still.
        let emergency_step = policy.evaluate_step(current, 3.8, still_ctx);
        assert_eq!(emergency_step.active_tier, PersonaLodTier::HeroLod0);
        assert_eq!(
            emergency_step.swap_decision,
            SwapDecision::Allowed(SwapMaskReason::EmergencyMargin)
        );
    }

    #[test]
    fn screen_height_projection_and_blue_noise_dither_behave_accurately() {
        let th = CrowdLodThresholds::default();

        // Reference person (1.72 m, 50 deg vFOV) projected classification matches distance classification.
        for &d in &[3.0_f32, 9.5, 10.5, 25.5, 26.5, 51.5, 52.5, 95.0] {
            assert_eq!(
                th.classify_projected(d, DEFAULT_REFERENCE_HEIGHT_M, DEFAULT_REFERENCE_VFOV_RAD),
                th.classify_distance(d),
                "projected and distance classification should agree at d={d} m"
            );
        }

        // Narrow zoom (25 deg vFOV) pulls a 16 m person into HeroLod0.
        let zoomed_tier = th.classify_projected(16.0, DEFAULT_REFERENCE_HEIGHT_M, 25.0_f32.to_radians());
        assert_eq!(zoomed_tier, PersonaLodTier::HeroLod0);

        // Blue-noise dither mean coverage closely tracks blend_t.
        let mut hits = 0usize;
        let samples = 64 * 64;
        for y in 0..64 {
            for x in 0..64 {
                if blue_noise_lod_transition(x, y, 0.35) {
                    hits += 1;
                }
            }
        }
        let frac = (hits as f32) / (samples as f32);
        assert!(
            (frac - 0.35).abs() < 0.02,
            "blue-noise coverage {frac:.4} drifted from 0.35"
        );
    }
}
