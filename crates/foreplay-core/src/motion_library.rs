// SPDX-License-Identifier: MPL-2.0

//! Pure-Rust, zero-external-asset Unified Motion Library for Convergence deferred
//! locomotion and action domains (`Combat`, `Swimming`, `SportsAndSkate`,
//! `ParkourAndClimb`, `AerialAndFlight`).
//!
//! Provides deterministic phase-synced motion matching (`MotionLibrary::query_best_clip`)
//! returning primary clip selection, normalized smooth blend weights summing to `1.0`,
//! phase synchronization, and IK foot/hand lock masks.

use serde::{Deserialize, Serialize};

/// Stable numeric identifier for a clip registered in [`MotionLibrary`].
pub type MotionClipId = u32;

/// Convergence deferred motion domains covered by [`MotionLibrary`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MotionDomain {
    Combat,
    Swimming,
    SportsAndSkate,
    ParkourAndClimb,
    AerialAndFlight,
}

impl MotionDomain {
    /// All supported Convergence motion domains in canonical order.
    pub const ALL: [Self; 5] = [
        Self::Combat,
        Self::Swimming,
        Self::SportsAndSkate,
        Self::ParkourAndClimb,
        Self::AerialAndFlight,
    ];
}

/// Bitmask of locked IK end-effectors at a given clip phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FootLockMask(pub u8);

impl FootLockMask {
    pub const NONE: Self = Self(0);
    pub const LEFT_FOOT: Self = Self(1 << 0);
    pub const RIGHT_FOOT: Self = Self(1 << 1);
    pub const LEFT_HAND: Self = Self(1 << 2);
    pub const RIGHT_HAND: Self = Self(1 << 3);
    pub const BOTH_FEET: Self = Self(Self::LEFT_FOOT.0 | Self::RIGHT_FOOT.0);
    pub const BOTH_HANDS: Self = Self(Self::LEFT_HAND.0 | Self::RIGHT_HAND.0);

    /// Raw bitfield value.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Combine two masks with bitwise OR.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns true if all bits in `flag` are set.
    #[must_use]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Returns true if the left foot IK lock is active.
    #[must_use]
    pub const fn left_foot_locked(self) -> bool {
        self.contains(Self::LEFT_FOOT)
    }

    /// Returns true if the right foot IK lock is active.
    #[must_use]
    pub const fn right_foot_locked(self) -> bool {
        self.contains(Self::RIGHT_FOOT)
    }
}

/// Procedural metadata descriptor for a single motion clip.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotionClipDescriptor {
    pub id: MotionClipId,
    pub name: String,
    pub domain: MotionDomain,
    /// Canonical action/sub-state tag used for deterministic query biasing.
    pub action_tag: String,
    /// Clip duration in seconds (`> 0.0`).
    pub duration_s: f32,
    /// Whether the clip loops seamlessly or clamps as a one-shot action.
    pub looping: bool,
    /// Nominal horizontal/forward speed (`m/s`).
    pub nominal_speed_mps: f32,
    /// Nominal vertical velocity (`m/s`, positive = up, negative = down/dive).
    pub nominal_vertical_mps: f32,
    /// Nominal lateral lean / bank / turn bias in `[-1.0, 1.0]` (`-1` = left, `+1` = right).
    pub nominal_lateral_bias: f32,
    /// Normalized phase window `[start, end)` where left foot is locked to ground/deck.
    pub left_foot_lock_window: (f32, f32),
    /// Normalized phase window `[start, end)` where right foot is locked to ground/deck.
    pub right_foot_lock_window: (f32, f32),
    /// Additional constant contact locks (e.g., hand locks during climbing/mantling).
    pub extra_contact_locks: FootLockMask,
    /// Recommended crossfade duration (`s`).
    pub blend_in_s: f32,
    /// Root-motion displacement over one full cycle (`m`).
    pub root_displacement_m: f32,
}

impl MotionClipDescriptor {
    /// Evaluate the active IK foot/hand lock mask at normalized `phase` in `[0.0, 1.0)`.
    #[must_use]
    pub fn foot_lock_at_phase(&self, phase: f32) -> FootLockMask {
        let p = if phase.is_finite() {
            phase.rem_euclid(1.0)
        } else {
            0.0
        };
        let mut mask = self.extra_contact_locks;
        if phase_in_window(p, self.left_foot_lock_window) {
            mask = mask.union(FootLockMask::LEFT_FOOT);
        }
        if phase_in_window(p, self.right_foot_lock_window) {
            mask = mask.union(FootLockMask::RIGHT_FOOT);
        }
        mask
    }
}

fn phase_in_window(phase: f32, window: (f32, f32)) -> bool {
    let (start, end) = window;
    if !start.is_finite() || !end.is_finite() {
        return false;
    }
    if (end - start).abs() < 1e-6 {
        return false;
    }
    if start < end {
        phase >= start && phase < end
    } else {
        // Wrap-around window (e.g. [0.85, 0.15)).
        phase >= start || phase < end
    }
}

/// Deterministic motion-matching query submitted to [`MotionLibrary::query_best_clip`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotionBlendQuery {
    pub domain: MotionDomain,
    /// Optional action/sub-state hint (e.g. `"kickflip"`, `"slash_2"`, `"wallrun_left"`).
    pub action_hint: Option<String>,
    /// Current horizontal/forward speed (`m/s`).
    pub speed_mps: f32,
    /// Current vertical velocity (`m/s`).
    pub vertical_mps: f32,
    /// Lateral lean / bank / turn bias in `[-1.0, 1.0]`.
    pub lateral_bias: f32,
    /// Current normalized playback phase in `[0.0, 1.0)`.
    pub current_phase: f32,
    /// Simulation step delta (`s`) for deterministic phase advancement.
    pub dt_s: f32,
    /// Optional previous clip ID to apply slight hysteresis and avoid flickering.
    pub previous_clip_id: Option<MotionClipId>,
    /// Softmax blend temperature (`> 0.0`); lower values sharpen weight toward top clip.
    pub blend_temperature: f32,
    /// Maximum number of clips included in [`MotionBlendResult::blend_entries`].
    pub max_blend_clips: usize,
}

impl MotionBlendQuery {
    /// Construct a default query for a specific [`MotionDomain`].
    #[must_use]
    pub fn for_domain(domain: MotionDomain) -> Self {
        Self {
            domain,
            action_hint: None,
            speed_mps: 0.0,
            vertical_mps: 0.0,
            lateral_bias: 0.0,
            current_phase: 0.0,
            dt_s: 0.0,
            previous_clip_id: None,
            blend_temperature: 0.75,
            max_blend_clips: 3,
        }
    }
}

/// Single weighted clip contribution in a [`MotionBlendResult`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotionBlendEntry {
    pub clip_id: MotionClipId,
    pub weight: f32,
    pub normalized_phase: f32,
    pub foot_lock_mask: FootLockMask,
    pub match_cost: f32,
}

/// Result of a deterministic phase-synced motion-matching query.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotionBlendResult {
    /// Primary (highest-weight) matched clip ID.
    pub clip_id: MotionClipId,
    /// Canonical name of the primary matched clip.
    pub clip_name: String,
    /// Primary clip blend weight in `(0.0, 1.0]`.
    pub blend_weight: f32,
    /// Phase-synced normalized playback phase in `[0.0, 1.0)`.
    pub normalized_phase: f32,
    /// Active IK foot/hand lock mask for the primary clip at `normalized_phase`.
    pub foot_lock_mask: FootLockMask,
    /// Normalized top-K blend entries whose `weight` fields sum to `1.0`.
    pub blend_entries: Vec<MotionBlendEntry>,
}

/// Unified pure-Rust motion library covering all Convergence deferred motion domains.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotionLibrary {
    clips: Vec<MotionClipDescriptor>,
    next_id: MotionClipId,
}

impl Default for MotionLibrary {
    fn default() -> Self {
        Self::convergence_default()
    }
}

impl MotionLibrary {
    /// Create an empty motion library.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            clips: Vec::new(),
            next_id: 1,
        }
    }

    /// Construct the complete Convergence deferred motion library covering all 5 domains.
    #[must_use]
    pub fn convergence_default() -> Self {
        let mut lib = Self::empty();

        // 1. Combat (3-hit slash combo, parry guard, parry riposte, heavy stagger, dodge roll)
        lib.register_built_in(
            "combat_slash_1",
            MotionDomain::Combat,
            "slash_1",
            0.52,
            false,
            2.2,
            0.0,
            -0.35,
            (0.0, 0.45),
            (0.35, 1.0),
            FootLockMask::NONE,
            0.08,
            0.85,
        );
        lib.register_built_in(
            "combat_slash_2",
            MotionDomain::Combat,
            "slash_2",
            0.56,
            false,
            2.8,
            0.0,
            0.40,
            (0.25, 0.90),
            (0.0, 0.35),
            FootLockMask::NONE,
            0.08,
            1.05,
        );
        lib.register_built_in(
            "combat_slash_3",
            MotionDomain::Combat,
            "slash_3",
            0.72,
            false,
            3.6,
            0.15,
            0.0,
            (0.55, 1.0),
            (0.50, 1.0),
            FootLockMask::NONE,
            0.10,
            1.45,
        );
        lib.register_built_in(
            "combat_parry_guard",
            MotionDomain::Combat,
            "parry_guard",
            0.40,
            true,
            0.4,
            0.0,
            0.0,
            (0.0, 1.0),
            (0.0, 1.0),
            FootLockMask::NONE,
            0.06,
            0.0,
        );
        lib.register_built_in(
            "combat_parry_riposte",
            MotionDomain::Combat,
            "parry_riposte",
            0.64,
            false,
            4.2,
            0.0,
            0.25,
            (0.40, 0.95),
            (0.0, 0.45),
            FootLockMask::NONE,
            0.06,
            1.30,
        );
        lib.register_built_in(
            "combat_heavy_stagger",
            MotionDomain::Combat,
            "heavy_stagger",
            0.85,
            false,
            -1.5,
            0.0,
            0.0,
            (0.65, 1.0),
            (0.60, 1.0),
            FootLockMask::NONE,
            0.08,
            -0.90,
        );
        lib.register_built_in(
            "combat_dodge_roll",
            MotionDomain::Combat,
            "dodge_roll",
            0.62,
            false,
            6.2,
            -0.2,
            0.0,
            (0.75, 1.0),
            (0.70, 1.0),
            FootLockMask::NONE,
            0.07,
            3.10,
        );

        // 2. Swimming (tread water, breaststroke, freestyle sprint, dive plunge, underwater turn)
        lib.register_built_in(
            "swim_tread_water",
            MotionDomain::Swimming,
            "tread_water",
            1.20,
            true,
            0.2,
            0.0,
            0.0,
            (0.0, 0.0),
            (0.0, 0.0),
            FootLockMask::NONE,
            0.20,
            0.0,
        );
        lib.register_built_in(
            "swim_breaststroke",
            MotionDomain::Swimming,
            "breaststroke",
            1.05,
            true,
            1.9,
            0.0,
            0.0,
            (0.0, 0.0),
            (0.0, 0.0),
            FootLockMask::NONE,
            0.18,
            1.95,
        );
        lib.register_built_in(
            "swim_freestyle_sprint",
            MotionDomain::Swimming,
            "freestyle_sprint",
            0.78,
            true,
            3.8,
            0.0,
            0.0,
            (0.0, 0.0),
            (0.0, 0.0),
            FootLockMask::NONE,
            0.15,
            2.95,
        );
        lib.register_built_in(
            "swim_dive_plunge",
            MotionDomain::Swimming,
            "dive_plunge",
            0.85,
            false,
            2.4,
            -3.2,
            0.0,
            (0.0, 0.0),
            (0.0, 0.0),
            FootLockMask::NONE,
            0.12,
            2.20,
        );
        lib.register_built_in(
            "swim_underwater_turn",
            MotionDomain::Swimming,
            "underwater_turn",
            0.90,
            false,
            1.6,
            -0.3,
            0.85,
            (0.0, 0.0),
            (0.0, 0.0),
            FootLockMask::NONE,
            0.14,
            0.80,
        );

        // 3. SportsAndSkate (push, ollie, kickflip, rail grind, manual balance, revert, bail-tuck)
        lib.register_built_in(
            "skate_push",
            MotionDomain::SportsAndSkate,
            "push",
            0.68,
            true,
            5.5,
            0.0,
            0.0,
            (0.0, 1.0),
            (0.25, 0.55),
            FootLockMask::NONE,
            0.10,
            3.70,
        );
        lib.register_built_in(
            "skate_ollie",
            MotionDomain::SportsAndSkate,
            "ollie",
            0.64,
            false,
            6.5,
            4.5,
            0.0,
            (0.0, 0.15),
            (0.0, 0.12),
            FootLockMask::NONE,
            0.06,
            4.10,
        );
        lib.register_built_in(
            "skate_kickflip",
            MotionDomain::SportsAndSkate,
            "kickflip",
            0.70,
            false,
            6.8,
            4.8,
            -0.45,
            (0.80, 1.0),
            (0.80, 1.0),
            FootLockMask::NONE,
            0.06,
            4.50,
        );
        lib.register_built_in(
            "skate_rail_grind",
            MotionDomain::SportsAndSkate,
            "rail_grind",
            0.80,
            true,
            7.2,
            0.0,
            0.15,
            (0.0, 1.0),
            (0.0, 1.0),
            FootLockMask::NONE,
            0.08,
            5.75,
        );
        lib.register_built_in(
            "skate_manual_balance",
            MotionDomain::SportsAndSkate,
            "manual_balance",
            0.95,
            true,
            5.8,
            0.0,
            0.0,
            (0.0, 1.0),
            (0.0, 1.0),
            FootLockMask::NONE,
            0.10,
            5.50,
        );
        lib.register_built_in(
            "skate_revert",
            MotionDomain::SportsAndSkate,
            "revert",
            0.48,
            false,
            5.2,
            0.0,
            0.90,
            (0.0, 1.0),
            (0.0, 1.0),
            FootLockMask::NONE,
            0.07,
            2.20,
        );
        lib.register_built_in(
            "skate_bail_tuck",
            MotionDomain::SportsAndSkate,
            "bail_tuck",
            0.75,
            false,
            8.5,
            -2.4,
            0.0,
            (0.0, 0.0),
            (0.0, 0.0),
            FootLockMask::NONE,
            0.05,
            3.80,
        );

        // 4. ParkourAndClimb (vault, wallrun L/R, ledge mantle, free-climb reach, dyno leap, slide)
        lib.register_built_in(
            "parkour_vault",
            MotionDomain::ParkourAndClimb,
            "vault",
            0.58,
            false,
            5.8,
            1.4,
            0.0,
            (0.75, 1.0),
            (0.80, 1.0),
            FootLockMask::LEFT_HAND,
            0.08,
            2.80,
        );
        lib.register_built_in(
            "parkour_wallrun_left",
            MotionDomain::ParkourAndClimb,
            "wallrun_left",
            0.72,
            true,
            7.4,
            0.6,
            -0.85,
            (0.10, 0.45),
            (0.55, 0.90),
            FootLockMask::NONE,
            0.08,
            5.20,
        );
        lib.register_built_in(
            "parkour_wallrun_right",
            MotionDomain::ParkourAndClimb,
            "wallrun_right",
            0.72,
            true,
            7.4,
            0.6,
            0.85,
            (0.55, 0.90),
            (0.10, 0.45),
            FootLockMask::NONE,
            0.08,
            5.20,
        );
        lib.register_built_in(
            "parkour_ledge_mantle",
            MotionDomain::ParkourAndClimb,
            "ledge_mantle",
            0.88,
            false,
            1.2,
            2.4,
            0.0,
            (0.70, 1.0),
            (0.75, 1.0),
            FootLockMask::BOTH_HANDS,
            0.10,
            1.10,
        );
        lib.register_built_in(
            "parkour_free_climb_reach",
            MotionDomain::ParkourAndClimb,
            "free_climb_reach",
            0.82,
            true,
            0.6,
            1.5,
            0.0,
            (0.0, 0.65),
            (0.35, 1.0),
            FootLockMask::BOTH_HANDS,
            0.12,
            0.90,
        );
        lib.register_built_in(
            "parkour_dyno_leap",
            MotionDomain::ParkourAndClimb,
            "dyno_leap",
            0.68,
            false,
            2.6,
            4.8,
            0.0,
            (0.0, 0.12),
            (0.0, 0.12),
            FootLockMask::NONE,
            0.06,
            2.10,
        );
        lib.register_built_in(
            "parkour_slide",
            MotionDomain::ParkourAndClimb,
            "slide",
            0.76,
            false,
            8.2,
            -0.3,
            0.0,
            (0.0, 0.85),
            (0.0, 0.40),
            FootLockMask::NONE,
            0.08,
            4.80,
        );

        // 5. AerialAndFlight (wingsuit bank L/R, dive tuck, flare stall, parachute canopy)
        lib.register_built_in(
            "aerial_wingsuit_bank_left",
            MotionDomain::AerialAndFlight,
            "wingsuit_bank_left",
            1.10,
            true,
            34.0,
            -8.5,
            -0.85,
            (0.0, 0.0),
            (0.0, 0.0),
            FootLockMask::NONE,
            0.18,
            37.0,
        );
        lib.register_built_in(
            "aerial_wingsuit_bank_right",
            MotionDomain::AerialAndFlight,
            "wingsuit_bank_right",
            1.10,
            true,
            34.0,
            -8.5,
            0.85,
            (0.0, 0.0),
            (0.0, 0.0),
            FootLockMask::NONE,
            0.18,
            37.0,
        );
        lib.register_built_in(
            "aerial_dive_tuck",
            MotionDomain::AerialAndFlight,
            "dive_tuck",
            0.90,
            true,
            46.0,
            -26.0,
            0.0,
            (0.0, 0.0),
            (0.0, 0.0),
            FootLockMask::NONE,
            0.14,
            41.0,
        );
        lib.register_built_in(
            "aerial_flare_stall",
            MotionDomain::AerialAndFlight,
            "flare_stall",
            0.85,
            false,
            16.0,
            1.5,
            0.0,
            (0.0, 0.0),
            (0.0, 0.0),
            FootLockMask::NONE,
            0.12,
            12.0,
        );
        lib.register_built_in(
            "aerial_parachute_canopy",
            MotionDomain::AerialAndFlight,
            "parachute_canopy",
            1.40,
            true,
            7.5,
            -4.2,
            0.0,
            (0.0, 0.0),
            (0.0, 0.0),
            FootLockMask::BOTH_HANDS,
            0.22,
            10.5,
        );

        lib
    }

    #[allow(clippy::too_many_arguments)]
    fn register_built_in(
        &mut self,
        name: &str,
        domain: MotionDomain,
        action_tag: &str,
        duration_s: f32,
        looping: bool,
        nominal_speed_mps: f32,
        nominal_vertical_mps: f32,
        nominal_lateral_bias: f32,
        left_foot_lock_window: (f32, f32),
        right_foot_lock_window: (f32, f32),
        extra_contact_locks: FootLockMask,
        blend_in_s: f32,
        root_displacement_m: f32,
    ) -> MotionClipId {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.clips.push(MotionClipDescriptor {
            id,
            name: name.to_string(),
            domain,
            action_tag: action_tag.to_string(),
            duration_s: duration_s.max(0.05),
            looping,
            nominal_speed_mps,
            nominal_vertical_mps,
            nominal_lateral_bias: nominal_lateral_bias.clamp(-1.0, 1.0),
            left_foot_lock_window,
            right_foot_lock_window,
            extra_contact_locks,
            blend_in_s: blend_in_s.max(0.01),
            root_displacement_m,
        });
        id
    }

    /// Register a custom clip descriptor and return its assigned [`MotionClipId`].
    pub fn register_clip(&mut self, mut descriptor: MotionClipDescriptor) -> MotionClipId {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        descriptor.id = id;
        descriptor.duration_s = descriptor.duration_s.max(0.05);
        descriptor.nominal_lateral_bias = descriptor.nominal_lateral_bias.clamp(-1.0, 1.0);
        self.clips.push(descriptor);
        id
    }

    /// Total number of clips registered across all domains.
    #[must_use]
    pub fn len(&self) -> usize {
        self.clips.len()
    }

    /// Returns true if no clips are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }

    /// Look up a clip by ID.
    #[must_use]
    pub fn get_clip(&self, id: MotionClipId) -> Option<&MotionClipDescriptor> {
        self.clips.iter().find(|clip| clip.id == id)
    }

    /// Return all clips registered under `domain` in deterministic registration order.
    #[must_use]
    pub fn clips_in_domain(&self, domain: MotionDomain) -> Vec<&MotionClipDescriptor> {
        self.clips
            .iter()
            .filter(|clip| clip.domain == domain)
            .collect()
    }

    /// Find a clip by domain and canonical `action_tag`.
    #[must_use]
    pub fn find_by_tag(
        &self,
        domain: MotionDomain,
        action_tag: &str,
    ) -> Option<&MotionClipDescriptor> {
        self.clips
            .iter()
            .find(|clip| clip.domain == domain && clip.action_tag == action_tag)
    }

    /// Deterministic phase-synced motion matching and smooth multi-clip blend query.
    ///
    /// Returns `None` only when `query.domain` has zero registered clips.
    #[must_use]
    pub fn query_best_clip(&self, query: &MotionBlendQuery) -> Option<MotionBlendResult> {
        let speed = sanitize_f32(query.speed_mps);
        let vert = sanitize_f32(query.vertical_mps);
        let lateral = sanitize_f32(query.lateral_bias).clamp(-1.0, 1.0);
        let base_phase = sanitize_f32(query.current_phase).rem_euclid(1.0);
        let dt_s = sanitize_f32(query.dt_s).max(0.0);
        let temp = if query.blend_temperature.is_finite() && query.blend_temperature > 1e-4 {
            query.blend_temperature
        } else {
            0.75
        };

        let mut scored: Vec<(&MotionClipDescriptor, f32)> = self
            .clips
            .iter()
            .filter(|clip| clip.domain == query.domain)
            .map(|clip| {
                let speed_scale = if query.domain == MotionDomain::AerialAndFlight {
                    12.0
                } else {
                    4.0
                };
                let speed_diff = (speed - clip.nominal_speed_mps) / speed_scale;
                let vert_diff = (vert - clip.nominal_vertical_mps) / speed_scale;
                let lat_diff = (lateral - clip.nominal_lateral_bias) * 2.0;

                let mut cost =
                    speed_diff * speed_diff + vert_diff * vert_diff + lat_diff * lat_diff;

                if let Some(hint) = query.action_hint.as_deref() {
                    if clip.action_tag == hint || clip.name == hint {
                        // Exact action tag match strongly prefers this clip.
                    } else if clip.action_tag.contains(hint) || clip.name.contains(hint) {
                        cost += 0.35;
                    } else {
                        cost += 4.5;
                    }
                }

                if query.previous_clip_id == Some(clip.id) {
                    cost = (cost - 0.05).max(0.0);
                }

                (clip, cost)
            })
            .collect();

        if scored.is_empty() {
            return None;
        }

        // Deterministic sort: lowest cost first, tie-break by clip ID.
        scored.sort_by(|(a_clip, a_cost), (b_clip, b_cost)| {
            a_cost
                .total_cmp(b_cost)
                .then_with(|| a_clip.id.cmp(&b_clip.id))
        });

        let k = query.max_blend_clips.max(1).min(scored.len());
        let top = &scored[..k];
        let min_cost = top[0].1;

        let mut raw_weights: Vec<f32> = Vec::with_capacity(k);
        let mut weight_sum = 0.0_f32;
        for &(_, cost) in top {
            let w = (-(cost - min_cost) / temp).exp();
            raw_weights.push(w);
            weight_sum += w;
        }

        // Normalize weights so they sum strictly to 1.0.
        let mut weights: Vec<f32> = if weight_sum > 0.0 && weight_sum.is_finite() {
            raw_weights.iter().map(|&w| w / weight_sum).collect()
        } else {
            let mut fallback = vec![0.0_f32; k];
            fallback[0] = 1.0;
            fallback
        };
        if weights.len() > 1 {
            let tail_sum: f32 = weights[1..].iter().sum();
            weights[0] = (1.0 - tail_sum).clamp(0.0, 1.0);
        } else {
            weights[0] = 1.0;
        }

        // Phase-synced effective cycle duration across active blend contributors.
        let effective_duration_s: f32 = top
            .iter()
            .zip(weights.iter())
            .map(|((clip, _), &w)| clip.duration_s * w)
            .sum::<f32>()
            .max(0.05);

        let primary_clip = top[0].0;
        let phase_step = dt_s / effective_duration_s;
        let normalized_phase = if primary_clip.looping {
            (base_phase + phase_step).rem_euclid(1.0)
        } else {
            (base_phase + phase_step).clamp(0.0, 0.999_999)
        };

        let mut blend_entries = Vec::with_capacity(k);
        for (&(clip, cost), &weight) in top.iter().zip(weights.iter()) {
            let entry_phase = if clip.looping {
                normalized_phase
            } else {
                normalized_phase.clamp(0.0, 0.999_999)
            };
            blend_entries.push(MotionBlendEntry {
                clip_id: clip.id,
                weight,
                normalized_phase: entry_phase,
                foot_lock_mask: clip.foot_lock_at_phase(entry_phase),
                match_cost: cost,
            });
        }

        let primary_entry = blend_entries[0];
        Some(MotionBlendResult {
            clip_id: primary_clip.id,
            clip_name: primary_clip.name.clone(),
            blend_weight: primary_entry.weight,
            normalized_phase: primary_entry.normalized_phase,
            foot_lock_mask: primary_entry.foot_lock_mask,
            blend_entries,
        })
    }

    /// Canonical FNV-1a 64-bit digest of the registered library catalog.
    #[must_use]
    pub fn catalog_digest(&self) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mix_bytes = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        for clip in &self.clips {
            mix_bytes(&mut hash, &clip.id.to_le_bytes());
            mix_bytes(&mut hash, &[clip.domain as u8]);
            mix_bytes(&mut hash, clip.name.as_bytes());
            mix_bytes(&mut hash, clip.action_tag.as_bytes());
            mix_bytes(&mut hash, &clip.duration_s.to_bits().to_le_bytes());
            mix_bytes(&mut hash, &[u8::from(clip.looping)]);
        }
        hash
    }
}

fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_convergence_domain_has_expected_clips() {
        let lib = MotionLibrary::convergence_default();

        for domain in MotionDomain::ALL {
            let clips = lib.clips_in_domain(domain);
            assert!(
                !clips.is_empty(),
                "domain {domain:?} must contain built-in motion clips"
            );
            for clip in clips {
                assert!(clip.duration_s > 0.0);
                assert!(clip.blend_in_s > 0.0);
            }
        }

        // Verify all required maneuver tags exist across the 5 domains.
        let required: &[(MotionDomain, &[&str])] = &[
            (
                MotionDomain::Combat,
                &[
                    "slash_1",
                    "slash_2",
                    "slash_3",
                    "parry_guard",
                    "parry_riposte",
                    "heavy_stagger",
                    "dodge_roll",
                ],
            ),
            (
                MotionDomain::Swimming,
                &[
                    "tread_water",
                    "breaststroke",
                    "freestyle_sprint",
                    "dive_plunge",
                    "underwater_turn",
                ],
            ),
            (
                MotionDomain::SportsAndSkate,
                &[
                    "push",
                    "ollie",
                    "kickflip",
                    "rail_grind",
                    "manual_balance",
                    "revert",
                    "bail_tuck",
                ],
            ),
            (
                MotionDomain::ParkourAndClimb,
                &[
                    "vault",
                    "wallrun_left",
                    "wallrun_right",
                    "ledge_mantle",
                    "free_climb_reach",
                    "dyno_leap",
                    "slide",
                ],
            ),
            (
                MotionDomain::AerialAndFlight,
                &[
                    "wingsuit_bank_left",
                    "wingsuit_bank_right",
                    "dive_tuck",
                    "flare_stall",
                    "parachute_canopy",
                ],
            ),
        ];

        for &(domain, tags) in required {
            for &tag in tags {
                assert!(
                    lib.find_by_tag(domain, tag).is_some(),
                    "missing required clip '{tag}' in domain {domain:?}"
                );
            }
        }
        assert_eq!(lib.len(), 31);
        assert_ne!(lib.catalog_digest(), 0);
    }

    #[test]
    fn deterministic_matching_and_phase_synced_foot_locks() {
        let lib = MotionLibrary::convergence_default();

        // Parkour left vs right wallrun selection purely from kinematics (no action hint).
        let q_left = MotionBlendQuery {
            domain: MotionDomain::ParkourAndClimb,
            action_hint: None,
            speed_mps: 7.4,
            vertical_mps: 0.6,
            lateral_bias: -0.85,
            current_phase: 0.20,
            dt_s: 1.0 / 60.0,
            previous_clip_id: None,
            blend_temperature: 0.75,
            max_blend_clips: 3,
        };
        let res_a = lib.query_best_clip(&q_left).expect("wallrun left match");
        let res_b = lib.query_best_clip(&q_left).expect("wallrun left repeat");
        assert_eq!(
            res_a, res_b,
            "motion matching must be bit-exact deterministic"
        );
        assert_eq!(res_a.clip_name, "parkour_wallrun_left");
        assert!(res_a.foot_lock_mask.left_foot_locked());
        assert!(!res_a.foot_lock_mask.right_foot_locked());

        let mut q_right = q_left.clone();
        q_right.lateral_bias = 0.85;
        let res_right = lib.query_best_clip(&q_right).expect("wallrun right match");
        assert_eq!(res_right.clip_name, "parkour_wallrun_right");
        assert!(res_right.foot_lock_mask.right_foot_locked());

        // Aerial wingsuit dive vs parachute canopy.
        let q_dive = MotionBlendQuery {
            domain: MotionDomain::AerialAndFlight,
            action_hint: None,
            speed_mps: 45.0,
            vertical_mps: -25.0,
            lateral_bias: 0.0,
            current_phase: 0.1,
            dt_s: 0.05,
            previous_clip_id: None,
            blend_temperature: 0.6,
            max_blend_clips: 3,
        };
        let dive_res = lib.query_best_clip(&q_dive).expect("aerial dive match");
        assert_eq!(dive_res.clip_name, "aerial_dive_tuck");

        // Skate kickflip with hint.
        let q_kickflip = MotionBlendQuery {
            domain: MotionDomain::SportsAndSkate,
            action_hint: Some("kickflip".to_string()),
            speed_mps: 6.5,
            vertical_mps: 4.5,
            lateral_bias: -0.4,
            current_phase: 0.85,
            dt_s: 1.0 / 120.0,
            previous_clip_id: None,
            blend_temperature: 0.75,
            max_blend_clips: 3,
        };
        let kf_res = lib.query_best_clip(&q_kickflip).expect("kickflip match");
        assert_eq!(kf_res.clip_name, "skate_kickflip");
        assert!(kf_res.foot_lock_mask.contains(FootLockMask::BOTH_FEET));
    }

    #[test]
    fn blend_weights_are_smooth_and_sum_to_one_across_all_domains() {
        let lib = MotionLibrary::convergence_default();

        for domain in MotionDomain::ALL {
            for step in 0..8 {
                let speed = step as f32 * 5.0;
                let lateral = (step as f32 - 3.5) / 3.5;
                let query = MotionBlendQuery {
                    domain,
                    action_hint: None,
                    speed_mps: speed,
                    vertical_mps: if step % 2 == 0 { 0.5 } else { -2.0 },
                    lateral_bias: lateral,
                    current_phase: (step as f32 * 0.17) % 1.0,
                    dt_s: 1.0 / 60.0,
                    previous_clip_id: None,
                    blend_temperature: 0.8,
                    max_blend_clips: 4,
                };
                let result = lib
                    .query_best_clip(&query)
                    .expect("domain must yield a blend result");

                assert!(!result.blend_entries.is_empty());
                assert!(result.blend_weight > 0.0 && result.blend_weight <= 1.0);
                assert!((0.0..1.0).contains(&result.normalized_phase));

                let weight_sum: f32 = result.blend_entries.iter().map(|e| e.weight).sum();
                assert!(
                    (weight_sum - 1.0).abs() <= 1e-5,
                    "blend weights for {domain:?} step {step} must sum to 1.0, got {weight_sum}"
                );

                // Entries must be non-increasing by weight and all finite.
                for pair in result.blend_entries.windows(2) {
                    assert!(pair[0].weight >= pair[1].weight - 1e-6);
                    assert!(pair[0].weight.is_finite() && pair[1].weight.is_finite());
                }
            }
        }
    }

    #[test]
    fn non_finite_query_inputs_are_sanitized_without_nan() {
        let lib = MotionLibrary::convergence_default();
        let query = MotionBlendQuery {
            domain: MotionDomain::Swimming,
            action_hint: None,
            speed_mps: f32::NAN,
            vertical_mps: f32::INFINITY,
            lateral_bias: f32::NEG_INFINITY,
            current_phase: f32::NAN,
            dt_s: f32::NAN,
            previous_clip_id: None,
            blend_temperature: f32::NAN,
            max_blend_clips: 3,
        };
        let res = lib
            .query_best_clip(&query)
            .expect("sanitized query succeeds");
        assert!(res.blend_weight.is_finite());
        assert!(res.normalized_phase.is_finite());
        let sum: f32 = res.blend_entries.iter().map(|e| e.weight).sum();
        assert!((sum - 1.0).abs() <= 1e-5);
    }
}
