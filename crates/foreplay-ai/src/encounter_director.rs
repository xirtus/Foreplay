//! AAA AI Encounter Pacing Director & Combat Attack Token Pool.
//!
//! Clean-room `MPL-2.0` Rust implementation of Left 4 Dead / Doom Eternal / Hades-style
//! dynamic encounter pacing and tactical squad coordination:
//! - [`PacingPhase`] & [`EncounterPacingDirector`]: Intensity-curve state machine
//!   (`BuildUp` -> `Peak` -> `SustainPeak` -> `Relax`) driven by rolling player stress
//!   from [`PlayerTelemetry`], modulating spawn pressure, combat token aggression, and
//!   automatic breather windows when player stress spikes.
//! - [`CombatAttackTokenPool`] & [`CombatRoleToken`]: Hard-capped simultaneous melee,
//!   flank, and suppression attack tokens with per-agent release cooldowns and intelligent
//!   secondary tactical role assignment so large enemy groups never dogpile on one frame.
//! - [`SquadCallout`]: Global bark cooldown gating so squadmates coordinate callouts
//!   without talking over one another.
//! - **Deterministic & Rollback-Friendly:** Uses `BTreeMap` storage, transcendental-free
//!   smoothing, and canonical FNV-1a [`EncounterPacingDirector::state_hash`] for lockstep
//!   and rollback verification.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::BTreeMap;

use bevy_ecs::prelude::{Component, Resource};
use serde::{Deserialize, Serialize};

use crate::finite_math::{
    fnv1a_init, mix_bool, mix_f32, mix_u8, mix_u32, mix_u64, mix_usize, safe_clamp_f32, safe_dt,
    sanitize_f32,
};

mod challenge;
pub use challenge::{
    AuthoredChallenge, ChallengeChoice, ChallengeChoiceReason, ChallengeDirector,
    ChallengeDirectorConfig, ChallengeObservation, ChallengeObservationResult, ComfortEstimate,
};

#[inline]
fn sanitize_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_non_negative(value: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

/// Left 4 Dead / Doom Eternal / Hades-style encounter intensity phase.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum PacingPhase {
    /// Ramping tension and probing engagements before full assault.
    #[default]
    BuildUp,
    /// High-intensity climax with full attack token aggression and peak spawn pressure.
    Peak,
    /// Controlled continuation of peak pressure before giving the player relief.
    SustainPeak,
    /// Breather window with throttled aggression and suppressed spawns so the player can recover.
    Relax,
}

impl PacingPhase {
    const fn discriminant_u8(self) -> u8 {
        match self {
            Self::BuildUp => 0,
            Self::Peak => 1,
            Self::SustainPeak => 2,
            Self::Relax => 3,
        }
    }
}

/// Real-time player combat telemetry sampled by [`EncounterPacingDirector::tick`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlayerTelemetry {
    /// Remaining health ratio in `0.0..=1.0`.
    pub hp_fraction: f32,
    /// Recent damage absorbed by the player (supports normalized `0.0..=1.0` or raw HP values).
    pub recent_damage_taken: f32,
    /// Recent enemy kills scored by the player in the current evaluation window.
    pub recent_kills: u32,
    /// Recent shot/hit accuracy ratio in `0.0..=1.0`.
    pub accuracy_ratio: f32,
    /// Remaining ammunition ratio in `0.0..=1.0`.
    pub ammo_fraction: f32,
}

impl Default for PlayerTelemetry {
    fn default() -> Self {
        Self {
            hp_fraction: 1.0,
            recent_damage_taken: 0.0,
            recent_kills: 0,
            accuracy_ratio: 0.5,
            ammo_fraction: 1.0,
        }
    }
}

/// Tactical combat role assigned to an enemy agent by [`CombatAttackTokenPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CombatRoleToken {
    /// Direct close-quarters melee engagement slot (strictly capped).
    MeleeEngage,
    /// Left-wing flanking maneuver slot (shared flank cap).
    FlankLeft,
    /// Right-wing flanking maneuver slot (shared flank cap).
    FlankRight,
    /// Ranged suppressing fire slot (strictly capped).
    SuppressRanged,
    /// Defensive cover / spacing role (uncapped fallback and cooldown role).
    HoldCover,
}

impl CombatRoleToken {
    /// Returns `true` for active offensive attack tokens that consume pool capacity.
    pub const fn is_offensive(self) -> bool {
        !matches!(self, Self::HoldCover)
    }

    /// Returns a canonical vocalization/callout tag for this tactical role.
    pub const fn default_callout_tag(self) -> &'static str {
        match self {
            Self::MeleeEngage => "squad.melee_push",
            Self::FlankLeft => "squad.flank_left",
            Self::FlankRight => "squad.flank_right",
            Self::SuppressRanged => "squad.suppress_fire",
            Self::HoldCover => "squad.hold_cover",
        }
    }

    const fn discriminant_u8(self) -> u8 {
        match self {
            Self::MeleeEngage => 0,
            Self::FlankLeft => 1,
            Self::FlankRight => 2,
            Self::SuppressRanged => 3,
            Self::HoldCover => 4,
        }
    }
}

/// Internal deterministic record of an agent's active role assignment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct ActiveTokenAssignment {
    role: CombatRoleToken,
    dist_to_player: f32,
    assigned_at_secs: f32,
}

/// Hard-capped simultaneous combat attack token pool.
///
/// Guarantees that large enemy squads (e.g. 12+ agents) never dogpile the player on the
/// exact same frame by enforcing hard caps on simultaneous melee, flanking, and ranged
/// suppression roles while assigning intelligent secondary tactical roles (`FlankLeft`,
/// `FlankRight`, `SuppressRanged`, or `HoldCover`) to overflow agents.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CombatAttackTokenPool {
    /// Maximum simultaneous agents allowed in [`CombatRoleToken::MeleeEngage`].
    pub max_melee: usize,
    /// Maximum simultaneous agents allowed across [`CombatRoleToken::FlankLeft`] and [`CombatRoleToken::FlankRight`].
    pub max_flank: usize,
    /// Maximum simultaneous agents allowed in [`CombatRoleToken::SuppressRanged`].
    pub max_suppress: usize,
    /// Post-release cooldown in seconds before the same agent can reclaim an offensive token.
    pub token_cooldown_secs: f32,
    /// Dynamic aggression scale (`0.0..=1.0`) modulated by [`EncounterPacingDirector`].
    pub aggression_scale: f32,
    active_roles: BTreeMap<u32, ActiveTokenAssignment>,
    cooldown_until: BTreeMap<u32, f32>,
}

impl Default for CombatAttackTokenPool {
    fn default() -> Self {
        Self::new(2, 2, 3)
    }
}

impl CombatAttackTokenPool {
    /// Creates a new attack token pool with the given hard simultaneous role caps.
    pub fn new(max_melee: usize, max_flank: usize, max_suppress: usize) -> Self {
        Self {
            max_melee,
            max_flank,
            max_suppress,
            token_cooldown_secs: 1.5,
            aggression_scale: 1.0,
            active_roles: BTreeMap::new(),
            cooldown_until: BTreeMap::new(),
        }
    }

    /// Configures the post-release per-agent cooldown duration in seconds.
    pub fn with_cooldown(mut self, cooldown_secs: f32) -> Self {
        self.token_cooldown_secs = sanitize_non_negative(cooldown_secs);
        self
    }

    /// Sets the director-driven aggression scale (`0.0..=1.0`), throttling effective caps
    /// during [`PacingPhase::Relax`] while never exceeding the configured hard caps.
    pub fn set_aggression_scale(&mut self, scale: f32) {
        self.aggression_scale = sanitize_unit(scale);
    }

    /// Returns the current effective `(melee, flank, suppress)` caps after applying `aggression_scale`.
    pub fn effective_caps(&self) -> (usize, usize, usize) {
        let scale = sanitize_unit(self.aggression_scale);
        let scale_cap = |cap: usize| -> usize {
            if cap == 0 {
                return 0;
            }
            let scaled = (cap as f32 * scale).floor() as usize;
            scaled.min(cap)
        };
        (
            scale_cap(self.max_melee),
            scale_cap(self.max_flank),
            scale_cap(self.max_suppress),
        )
    }

    /// Returns the number of agents currently holding `role`.
    pub fn active_count(&self, role: CombatRoleToken) -> usize {
        self.active_roles
            .values()
            .filter(|entry| entry.role == role)
            .count()
    }

    /// Returns the combined number of agents holding `FlankLeft` or `FlankRight`.
    pub fn active_flank_count(&self) -> usize {
        self.active_roles
            .values()
            .filter(|entry| {
                matches!(
                    entry.role,
                    CombatRoleToken::FlankLeft | CombatRoleToken::FlankRight
                )
            })
            .count()
    }

    /// Returns the currently assigned tactical role for `agent_id`, if any.
    pub fn active_role(&self, agent_id: u32) -> Option<CombatRoleToken> {
        self.active_roles.get(&agent_id).map(|entry| entry.role)
    }

    /// Returns `true` if `agent_id` is currently on post-release attack cooldown at `now_secs`.
    pub fn is_on_cooldown(&self, agent_id: u32, now_secs: f32) -> bool {
        let now = sanitize_non_negative(now_secs);
        self.cooldown_until
            .get(&agent_id)
            .is_some_and(|&until| until.is_finite() && until > now)
    }

    /// Requests a combat role token for `agent_id`.
    ///
    /// Grants `preferred` if the agent is off cooldown and the corresponding role cap has
    /// remaining capacity. Otherwise, deterministically assigns an intelligent secondary
    /// tactical role (`FlankLeft` / `FlankRight` / `SuppressRanged` / `HoldCover`) based on
    /// `preferred`, `dist_to_player`, and available pool capacity.
    pub fn request_token(
        &mut self,
        agent_id: u32,
        preferred: CombatRoleToken,
        dist_to_player: f32,
        now_secs: f32,
    ) -> CombatRoleToken {
        let now = sanitize_non_negative(now_secs);
        let dist = sanitize_non_negative(dist_to_player);
        let (melee_cap, flank_cap, suppress_cap) = self.effective_caps();
        let on_cooldown = self.is_on_cooldown(agent_id, now);

        // If the agent already holds the exact preferred role, refresh its distance metadata
        // only when it is off cooldown (for offensive roles) and current occupancy still fits
        // within effective_caps() (e.g. Relax-phase throttling).
        if let Some(existing_role) = self.active_roles.get(&agent_id).map(|e| e.role)
            && existing_role == preferred
        {
            let cap_allows = match preferred {
                CombatRoleToken::HoldCover => true,
                CombatRoleToken::MeleeEngage => {
                    !on_cooldown && self.active_count(CombatRoleToken::MeleeEngage) <= melee_cap
                }
                CombatRoleToken::FlankLeft | CombatRoleToken::FlankRight => {
                    !on_cooldown && self.active_flank_count() <= flank_cap
                }
                CombatRoleToken::SuppressRanged => {
                    !on_cooldown
                        && self.active_count(CombatRoleToken::SuppressRanged) <= suppress_cap
                }
            };
            if cap_allows {
                if let Some(existing) = self.active_roles.get_mut(&agent_id) {
                    existing.dist_to_player = dist;
                }
                return preferred;
            }
        }

        // Remove any previous assignment before re-evaluating capacity so the agent does not
        // double-count against caps.
        self.active_roles.remove(&agent_id);

        // Agents on post-attack cooldown must hold cover until their turn recovers.
        if on_cooldown {
            self.active_roles.insert(
                agent_id,
                ActiveTokenAssignment {
                    role: CombatRoleToken::HoldCover,
                    dist_to_player: dist,
                    assigned_at_secs: now,
                },
            );
            return CombatRoleToken::HoldCover;
        }

        let melee_used = self.active_count(CombatRoleToken::MeleeEngage);
        let left_used = self.active_count(CombatRoleToken::FlankLeft);
        let right_used = self.active_count(CombatRoleToken::FlankRight);
        let flank_used = left_used + right_used;
        let suppress_used = self.active_count(CombatRoleToken::SuppressRanged);

        let balanced_flank = if left_used <= right_used {
            CombatRoleToken::FlankLeft
        } else {
            CombatRoleToken::FlankRight
        };

        let assigned = match preferred {
            CombatRoleToken::MeleeEngage => {
                if melee_used < melee_cap {
                    CombatRoleToken::MeleeEngage
                } else if flank_used < flank_cap {
                    balanced_flank
                } else if suppress_used < suppress_cap {
                    CombatRoleToken::SuppressRanged
                } else {
                    CombatRoleToken::HoldCover
                }
            }
            CombatRoleToken::FlankLeft | CombatRoleToken::FlankRight => {
                if flank_used < flank_cap {
                    preferred
                } else if dist <= 4.0 && melee_used < melee_cap {
                    CombatRoleToken::MeleeEngage
                } else if suppress_used < suppress_cap {
                    CombatRoleToken::SuppressRanged
                } else {
                    CombatRoleToken::HoldCover
                }
            }
            CombatRoleToken::SuppressRanged => {
                if suppress_used < suppress_cap {
                    CombatRoleToken::SuppressRanged
                } else if dist <= 18.0 && flank_used < flank_cap {
                    balanced_flank
                } else if dist <= 3.5 && melee_used < melee_cap {
                    CombatRoleToken::MeleeEngage
                } else {
                    CombatRoleToken::HoldCover
                }
            }
            CombatRoleToken::HoldCover => CombatRoleToken::HoldCover,
        };

        self.active_roles.insert(
            agent_id,
            ActiveTokenAssignment {
                role: assigned,
                dist_to_player: dist,
                assigned_at_secs: now,
            },
        );
        assigned
    }

    /// Releases `agent_id`'s current token and applies post-attack cooldown if the agent
    /// held an offensive role.
    pub fn release_token(&mut self, agent_id: u32, now_secs: f32) {
        let now = sanitize_non_negative(now_secs);
        let cooldown = sanitize_non_negative(self.token_cooldown_secs);
        if let Some(prev) = self.active_roles.remove(&agent_id)
            && prev.role.is_offensive()
            && cooldown > 0.0
        {
            let until = now + cooldown;
            if until.is_finite() {
                self.cooldown_until.insert(agent_id, until);
            }
        }
        self.cooldown_until
            .retain(|_, &mut until| until.is_finite() && until > now);
    }

    /// Computes a deterministic FNV-1a state hash of the pool for rollback verification.
    pub fn state_hash(&self) -> u64 {
        let mut h = fnv1a_init();
        h = mix_usize(h, self.max_melee);
        h = mix_usize(h, self.max_flank);
        h = mix_usize(h, self.max_suppress);
        h = mix_f32(h, sanitize_non_negative(self.token_cooldown_secs));
        h = mix_f32(h, sanitize_unit(self.aggression_scale));
        h = mix_usize(h, self.active_roles.len());
        for (&agent_id, assignment) in &self.active_roles {
            h = mix_u32(h, agent_id);
            h = mix_u8(h, assignment.role.discriminant_u8());
            h = mix_f32(h, assignment.dist_to_player);
            h = mix_f32(h, assignment.assigned_at_secs);
        }
        h = mix_usize(h, self.cooldown_until.len());
        for (&agent_id, &until) in &self.cooldown_until {
            h = mix_u32(h, agent_id);
            h = mix_f32(h, until);
        }
        h
    }

    /// Canonical FNV-1a state digest for oracle trace and rollback verification.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        self.state_hash()
    }
}

/// Tactical squad vocalization emitted when an NPC announces a role or maneuver.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct SquadCallout {
    pub speaker_id: u32,
    pub role: CombatRoleToken,
    pub message_tag: &'static str,
    pub timestamp_secs: f32,
}

/// Tunable configuration for [`EncounterPacingDirector`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EncounterDirectorConfig {
    /// Rolling player stress threshold (`0.0..=1.0`) to escalate from `BuildUp` to `Peak`.
    pub buildup_stress_threshold: f32,
    /// Minimum duration (seconds) spent in `BuildUp` before escalating to `Peak`.
    pub min_buildup_secs: f32,
    /// Duration (seconds) of the `Peak` climax phase before entering `SustainPeak`.
    pub peak_duration_secs: f32,
    /// Duration (seconds) of `SustainPeak` before transitioning to `Relax`.
    pub sustain_peak_duration_secs: f32,
    /// Minimum breather duration (seconds) in `Relax` before returning to `BuildUp`.
    pub relax_duration_secs: f32,
    /// Maximum duration (seconds) in `Relax` before resuming `BuildUp` even if stress lingers.
    pub max_relax_secs: f32,
    /// Rolling stress ceiling below which `Relax` may exit once `relax_duration_secs` has elapsed.
    pub relax_stress_threshold: f32,
    /// Stress spike threshold (`0.0..=1.0`) that immediately grants an emergency breather (`Relax`).
    pub emergency_breather_stress: f32,
    /// Exponential-style rise rate (per second) when instantaneous stress exceeds rolling stress.
    pub stress_rise_rate: f32,
    /// Exponential-style decay rate (per second) when instantaneous stress is below rolling stress.
    pub stress_decay_rate: f32,
    /// Global squad bark cooldown (seconds) so NPCs never talk over each other.
    pub global_bark_cooldown_secs: f32,
}

impl Default for EncounterDirectorConfig {
    fn default() -> Self {
        Self {
            buildup_stress_threshold: 0.58,
            min_buildup_secs: 3.0,
            peak_duration_secs: 6.0,
            sustain_peak_duration_secs: 5.0,
            relax_duration_secs: 5.0,
            max_relax_secs: 10.0,
            relax_stress_threshold: 0.30,
            emergency_breather_stress: 0.85,
            stress_rise_rate: 1.6,
            stress_decay_rate: 0.55,
            global_bark_cooldown_secs: 2.5,
        }
    }
}

impl EncounterDirectorConfig {
    fn sanitized(self) -> Self {
        let defaults = Self::default();
        let buildup_stress_threshold = sanitize_f32(
            self.buildup_stress_threshold,
            defaults.buildup_stress_threshold,
        )
        .clamp(0.0, 1.0);
        let min_buildup_secs =
            sanitize_f32(self.min_buildup_secs, defaults.min_buildup_secs).max(0.0);
        let peak_duration_secs =
            sanitize_f32(self.peak_duration_secs, defaults.peak_duration_secs).max(0.0);
        let sustain_peak_duration_secs = sanitize_f32(
            self.sustain_peak_duration_secs,
            defaults.sustain_peak_duration_secs,
        )
        .max(0.0);
        let relax_duration_secs =
            sanitize_f32(self.relax_duration_secs, defaults.relax_duration_secs).max(0.0);
        let max_relax_secs =
            sanitize_f32(self.max_relax_secs, defaults.max_relax_secs).max(relax_duration_secs);
        let relax_stress_threshold =
            sanitize_f32(self.relax_stress_threshold, defaults.relax_stress_threshold)
                .clamp(0.0, 1.0);
        let emergency_breather_stress = sanitize_f32(
            self.emergency_breather_stress,
            defaults.emergency_breather_stress,
        )
        .clamp(0.0, 1.0);
        let stress_rise_rate =
            sanitize_f32(self.stress_rise_rate, defaults.stress_rise_rate).max(0.0);
        let stress_decay_rate =
            sanitize_f32(self.stress_decay_rate, defaults.stress_decay_rate).max(0.0);
        let global_bark_cooldown_secs = sanitize_f32(
            self.global_bark_cooldown_secs,
            defaults.global_bark_cooldown_secs,
        )
        .max(0.0);
        Self {
            buildup_stress_threshold,
            min_buildup_secs,
            peak_duration_secs,
            sustain_peak_duration_secs,
            relax_duration_secs,
            max_relax_secs,
            relax_stress_threshold,
            emergency_breather_stress,
            stress_rise_rate,
            stress_decay_rate,
            global_bark_cooldown_secs,
        }
    }
}

/// Output produced by [`EncounterPacingDirector::tick`] for spawners, music, and combat AI.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EncounterDirectorDecision {
    pub phase: PacingPhase,
    pub player_stress: f32,
    pub spawn_pressure_multiplier: f32,
    pub token_aggression_scale: f32,
    pub breather_active: bool,
    pub phase_elapsed_secs: f32,
    pub tick_count: u64,
}

/// Deterministic AAA AI Encounter Pacing Director.
///
/// Combines an intensity-curve [`PacingPhase`] state machine, rolling player stress model,
/// integrated [`CombatAttackTokenPool`], and global [`SquadCallout`] bark gating.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EncounterPacingDirector {
    pub config: EncounterDirectorConfig,
    pub token_pool: CombatAttackTokenPool,
    phase: PacingPhase,
    player_stress: f32,
    phase_elapsed_secs: f32,
    elapsed_secs: f32,
    tick_count: u64,
    breather_active: bool,
    last_callout_secs: Option<f32>,
    last_callout_speaker: Option<u32>,
    last_callout_role: Option<CombatRoleToken>,
}

impl Default for EncounterPacingDirector {
    fn default() -> Self {
        Self::new(
            EncounterDirectorConfig::default(),
            CombatAttackTokenPool::default(),
        )
    }
}

impl EncounterPacingDirector {
    /// Creates a new [`EncounterPacingDirector`] with explicit config and attack token pool.
    pub fn new(config: EncounterDirectorConfig, mut token_pool: CombatAttackTokenPool) -> Self {
        token_pool.token_cooldown_secs = sanitize_non_negative(token_pool.token_cooldown_secs);
        token_pool.aggression_scale = sanitize_unit(token_pool.aggression_scale);
        Self {
            config: config.sanitized(),
            token_pool,
            phase: PacingPhase::BuildUp,
            player_stress: 0.0,
            phase_elapsed_secs: 0.0,
            elapsed_secs: 0.0,
            tick_count: 0,
            breather_active: false,
            last_callout_secs: None,
            last_callout_speaker: None,
            last_callout_role: None,
        }
    }

    /// Returns the current [`PacingPhase`].
    pub const fn phase(&self) -> PacingPhase {
        self.phase
    }

    /// Returns the current rolling player stress in `0.0..=1.0`.
    pub const fn player_stress(&self) -> f32 {
        self.player_stress
    }

    /// Returns `true` when the director is actively granting a breather window.
    pub const fn is_breather_active(&self) -> bool {
        self.breather_active
    }

    /// Returns total simulated elapsed time in seconds.
    pub const fn elapsed_secs(&self) -> f32 {
        self.elapsed_secs
    }

    /// Computes instantaneous player stress (`0.0..=1.0`) from raw [`PlayerTelemetry`].
    pub fn compute_instant_stress(telemetry: &PlayerTelemetry) -> f32 {
        let hp_missing = 1.0 - sanitize_unit(telemetry.hp_fraction);
        let dmg = sanitize_non_negative(telemetry.recent_damage_taken);
        // Smooth Michaelis-Menten saturation works cleanly for both normalized (0..1) and raw HP damage.
        let damage_pressure = if dmg > 0.0 { dmg / (dmg + 0.35) } else { 0.0 };
        let ammo_scarcity = 1.0 - sanitize_unit(telemetry.ammo_fraction);
        let kill_intensity = (telemetry.recent_kills as f32 / 8.0).clamp(0.0, 1.0);
        let accuracy_relief = sanitize_unit(telemetry.accuracy_ratio) * 0.10;

        (0.50 * hp_missing + 0.45 * damage_pressure + 0.15 * ammo_scarcity + 0.18 * kill_intensity
            - accuracy_relief)
            .clamp(0.0, 1.0)
    }

    /// Advances the pacing director by `dt_secs` using the latest [`PlayerTelemetry`].
    ///
    /// Updates rolling player stress (`0.0..=1.0`), transitions [`PacingPhase`]
    /// (`BuildUp` -> `Peak` -> `SustainPeak` -> `Relax`), modulates spawn pressure and
    /// [`CombatAttackTokenPool`] aggression, and enforces breather windows when player
    /// stress spikes.
    pub fn tick(&mut self, dt_secs: f32, telemetry: &PlayerTelemetry) -> EncounterDirectorDecision {
        let dt = safe_dt(dt_secs);
        let cfg = self.config.sanitized();
        self.tick_count = self.tick_count.saturating_add(1);
        self.elapsed_secs = sanitize_non_negative(self.elapsed_secs);
        self.phase_elapsed_secs = sanitize_non_negative(self.phase_elapsed_secs);
        self.player_stress = sanitize_unit(self.player_stress);

        let next_elapsed = self.elapsed_secs + dt;
        if next_elapsed.is_finite() {
            self.elapsed_secs = next_elapsed;
        }
        let next_phase_elapsed = self.phase_elapsed_secs + dt;
        if next_phase_elapsed.is_finite() {
            self.phase_elapsed_secs = next_phase_elapsed;
        }

        // Update rolling player stress with deterministic, transcendental-free smoothing.
        let target_stress = Self::compute_instant_stress(telemetry);
        let rate = if target_stress >= self.player_stress {
            cfg.stress_rise_rate
        } else {
            cfg.stress_decay_rate
        };
        let alpha = safe_clamp_f32(rate * dt, 0.0, 1.0);
        self.player_stress = safe_clamp_f32(
            self.player_stress + (target_stress - self.player_stress) * alpha,
            0.0,
            1.0,
        );

        // Evaluate phase transitions & emergency breather gate.
        match self.phase {
            PacingPhase::BuildUp => {
                if self.player_stress >= cfg.emergency_breather_stress {
                    self.transition_to(PacingPhase::Relax, true);
                } else if self.player_stress >= cfg.buildup_stress_threshold
                    && self.phase_elapsed_secs >= cfg.min_buildup_secs
                {
                    self.transition_to(PacingPhase::Peak, false);
                }
            }
            PacingPhase::Peak => {
                if self.player_stress >= cfg.emergency_breather_stress {
                    self.transition_to(PacingPhase::Relax, true);
                } else if self.phase_elapsed_secs >= cfg.peak_duration_secs {
                    self.transition_to(PacingPhase::SustainPeak, false);
                }
            }
            PacingPhase::SustainPeak => {
                if self.player_stress >= cfg.emergency_breather_stress
                    || self.phase_elapsed_secs >= cfg.sustain_peak_duration_secs
                {
                    self.transition_to(PacingPhase::Relax, true);
                }
            }
            PacingPhase::Relax => {
                self.breather_active = true;
                let min_met = self.phase_elapsed_secs >= cfg.relax_duration_secs;
                let cooled = self.player_stress <= cfg.relax_stress_threshold;
                let max_met = self.phase_elapsed_secs >= cfg.max_relax_secs;
                if min_met && (cooled || max_met) {
                    self.transition_to(PacingPhase::BuildUp, false);
                }
            }
        }

        // Compute phase-appropriate spawn pressure and attack token aggression.
        let (spawn_pressure_multiplier, token_aggression_scale) = match self.phase {
            PacingPhase::BuildUp => {
                let ramp = if cfg.min_buildup_secs > 0.0 {
                    safe_clamp_f32(self.phase_elapsed_secs / cfg.min_buildup_secs, 0.0, 1.0)
                } else {
                    1.0
                };
                (0.80 + 0.30 * ramp, 0.75)
            }
            PacingPhase::Peak => (1.35, 1.0),
            PacingPhase::SustainPeak => (1.15, 0.90),
            PacingPhase::Relax => {
                // During emergency high-stress breathers, drop spawn pressure to zero.
                let spawn = if self.player_stress >= cfg.emergency_breather_stress * 0.85 {
                    0.0
                } else {
                    0.20
                };
                (spawn, 0.35)
            }
        };

        self.token_pool.set_aggression_scale(token_aggression_scale);

        EncounterDirectorDecision {
            phase: self.phase,
            player_stress: self.player_stress,
            spawn_pressure_multiplier,
            token_aggression_scale,
            breather_active: self.breather_active,
            phase_elapsed_secs: self.phase_elapsed_secs,
            tick_count: self.tick_count,
        }
    }

    fn transition_to(&mut self, next: PacingPhase, breather: bool) {
        self.phase = next;
        self.phase_elapsed_secs = 0.0;
        self.breather_active = breather;
    }

    /// Attempts to emit a [`SquadCallout`] at `now_secs`, enforcing the global bark cooldown
    /// so squadmates never talk over each other.
    pub fn try_emit_callout(
        &mut self,
        speaker_id: u32,
        role: CombatRoleToken,
        message_tag: &'static str,
        now_secs: f32,
    ) -> Option<SquadCallout> {
        let now = sanitize_non_negative(now_secs);
        let cooldown = self.config.sanitized().global_bark_cooldown_secs;
        if let Some(last) = self.last_callout_secs {
            let elapsed = now - last;
            if !elapsed.is_finite() || elapsed < cooldown {
                return None;
            }
        }
        self.last_callout_secs = Some(now);
        self.last_callout_speaker = Some(speaker_id);
        self.last_callout_role = Some(role);
        Some(SquadCallout {
            speaker_id,
            role,
            message_tag,
            timestamp_secs: now,
        })
    }

    /// Convenience wrapper that requests a role token from the integrated
    /// [`CombatAttackTokenPool`] and optionally emits a gated [`SquadCallout`].
    pub fn request_token_with_callout(
        &mut self,
        agent_id: u32,
        preferred: CombatRoleToken,
        dist_to_player: f32,
        now_secs: f32,
    ) -> (CombatRoleToken, Option<SquadCallout>) {
        let role = self
            .token_pool
            .request_token(agent_id, preferred, dist_to_player, now_secs);
        let callout = self.try_emit_callout(agent_id, role, role.default_callout_tag(), now_secs);
        (role, callout)
    }

    /// Computes a deterministic 64-bit FNV-1a state hash for rollback/lockstep verification.
    pub fn state_hash(&self) -> u64 {
        let mut h = fnv1a_init();
        h = mix_u8(h, self.phase.discriminant_u8());
        h = mix_f32(h, self.player_stress);
        h = mix_f32(h, self.phase_elapsed_secs);
        h = mix_f32(h, self.elapsed_secs);
        h = mix_u64(h, self.tick_count);
        h = mix_bool(h, self.breather_active);
        match self.last_callout_secs {
            Some(secs) => {
                h = mix_u8(h, 1);
                h = mix_f32(h, secs);
            }
            None => {
                h = mix_u8(h, 0);
            }
        }
        match self.last_callout_speaker {
            Some(speaker) => {
                h = mix_u8(h, 1);
                h = mix_u32(h, speaker);
            }
            None => {
                h = mix_u8(h, 0);
            }
        }
        match self.last_callout_role {
            Some(role) => {
                h = mix_u8(h, 1);
                h = mix_u8(h, role.discriminant_u8());
            }
            None => {
                h = mix_u8(h, 0);
            }
        }
        let cfg = self.config.sanitized();
        h = mix_f32(h, cfg.buildup_stress_threshold);
        h = mix_f32(h, cfg.min_buildup_secs);
        h = mix_f32(h, cfg.peak_duration_secs);
        h = mix_f32(h, cfg.sustain_peak_duration_secs);
        h = mix_f32(h, cfg.relax_duration_secs);
        h = mix_f32(h, cfg.max_relax_secs);
        h = mix_f32(h, cfg.relax_stress_threshold);
        h = mix_f32(h, cfg.emergency_breather_stress);
        h = mix_f32(h, cfg.stress_rise_rate);
        h = mix_f32(h, cfg.stress_decay_rate);
        h = mix_f32(h, cfg.global_bark_cooldown_secs);
        mix_u64(h, self.token_pool.state_hash())
    }

    /// Canonical FNV-1a state digest for oracle trace and rollback verification.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        self.state_hash()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encounter_director_cycles_buildup_peak_relax_and_grants_breather_on_high_stress() {
        let mut director = EncounterPacingDirector::default();
        assert_eq!(director.phase(), PacingPhase::BuildUp);

        // 1. Sustained medium-high firefight ramps stress and escalates BuildUp -> Peak.
        let firefight = PlayerTelemetry {
            hp_fraction: 0.45,
            recent_damage_taken: 0.45,
            recent_kills: 5,
            accuracy_ratio: 0.50,
            ammo_fraction: 0.40,
        };
        let mut entered_peak = false;
        for _ in 0..40 {
            let decision = director.tick(0.1, &firefight);
            if decision.phase == PacingPhase::Peak {
                entered_peak = true;
                assert!(decision.spawn_pressure_multiplier > 1.2);
                assert!((decision.token_aggression_scale - 1.0).abs() < 1e-6);
                assert!(!decision.breather_active);
                break;
            }
        }
        assert!(entered_peak, "director should transition BuildUp -> Peak");

        // 2. Continuing through Peak -> SustainPeak -> Relax naturally completes the cycle.
        let mut saw_sustain = false;
        let mut saw_relax = false;
        for _ in 0..140 {
            let decision = director.tick(0.1, &firefight);
            if decision.phase == PacingPhase::SustainPeak {
                saw_sustain = true;
            }
            if decision.phase == PacingPhase::Relax {
                saw_relax = true;
                assert!(decision.breather_active);
                assert!(decision.spawn_pressure_multiplier <= 0.25);
                assert!(decision.token_aggression_scale < 0.5);
                break;
            }
        }
        assert!(saw_sustain, "director should pass through SustainPeak");
        assert!(saw_relax, "director should transition into Relax");

        // 3. Recovery telemetry cools stress during Relax and returns to BuildUp.
        let calm = PlayerTelemetry {
            hp_fraction: 0.90,
            recent_damage_taken: 0.0,
            recent_kills: 0,
            accuracy_ratio: 0.70,
            ammo_fraction: 0.90,
        };
        let mut returned_buildup = false;
        for _ in 0..100 {
            let decision = director.tick(0.1, &calm);
            if decision.phase == PacingPhase::BuildUp {
                returned_buildup = true;
                assert!(!decision.breather_active);
                break;
            }
        }
        assert!(
            returned_buildup,
            "director should return from Relax -> BuildUp after recovery"
        );

        // 4. Sudden extreme stress spike immediately grants an emergency breather!
        let critical_spike = PlayerTelemetry {
            hp_fraction: 0.10,
            recent_damage_taken: 0.95,
            recent_kills: 2,
            accuracy_ratio: 0.20,
            ammo_fraction: 0.10,
        };
        let mut emergency_breather_granted = false;
        for _ in 0..30 {
            let decision = director.tick(0.1, &critical_spike);
            if decision.phase == PacingPhase::Relax && decision.breather_active {
                emergency_breather_granted = true;
                assert_eq!(decision.spawn_pressure_multiplier, 0.0);
                break;
            }
        }
        assert!(
            emergency_breather_granted,
            "extreme player stress spike must immediately trigger a Relax breather window"
        );
    }

    #[test]
    fn attack_token_pool_prevents_12_enemy_dogpile_and_assigns_flank_and_cover() {
        let mut pool = CombatAttackTokenPool::new(2, 2, 3).with_cooldown(2.0);
        let now = 10.0;

        // 12 melee enemies all request MeleeEngage on the exact same frame!
        let mut assigned = Vec::with_capacity(12);
        for agent_id in 1..=12u32 {
            let role = pool.request_token(agent_id, CombatRoleToken::MeleeEngage, 3.0, now);
            assigned.push((agent_id, role));
        }

        let melee_count = assigned
            .iter()
            .filter(|(_, r)| *r == CombatRoleToken::MeleeEngage)
            .count();
        let flank_left_count = assigned
            .iter()
            .filter(|(_, r)| *r == CombatRoleToken::FlankLeft)
            .count();
        let flank_right_count = assigned
            .iter()
            .filter(|(_, r)| *r == CombatRoleToken::FlankRight)
            .count();
        let suppress_count = assigned
            .iter()
            .filter(|(_, r)| *r == CombatRoleToken::SuppressRanged)
            .count();
        let cover_count = assigned
            .iter()
            .filter(|(_, r)| *r == CombatRoleToken::HoldCover)
            .count();

        // Hard caps strictly enforced: 2 melee, 2 flank (1 left + 1 right), 3 suppress, 5 cover.
        assert_eq!(melee_count, 2);
        assert_eq!(flank_left_count, 1);
        assert_eq!(flank_right_count, 1);
        assert_eq!(suppress_count, 3);
        assert_eq!(cover_count, 5);
        assert_eq!(
            melee_count + flank_left_count + flank_right_count + suppress_count + cover_count,
            12
        );

        // Agent 1 releases its melee token -> goes on cooldown and cannot immediately re-grab melee,
        // while a fresh agent (13) can take the freed melee slot.
        pool.release_token(1, now + 0.5);
        assert_eq!(
            pool.request_token(1, CombatRoleToken::MeleeEngage, 2.0, now + 1.0),
            CombatRoleToken::HoldCover
        );
        assert_eq!(
            pool.request_token(13, CombatRoleToken::MeleeEngage, 2.0, now + 1.0),
            CombatRoleToken::MeleeEngage
        );
        assert_eq!(pool.active_count(CombatRoleToken::MeleeEngage), 2);
    }

    #[test]
    fn encounter_director_state_hash_is_deterministic_for_rollback() {
        let run_sequence = || {
            let mut dir = EncounterPacingDirector::default();
            let mut hashes = Vec::new();
            let telemetry_steps = [
                PlayerTelemetry {
                    hp_fraction: 0.90,
                    recent_damage_taken: 0.10,
                    recent_kills: 1,
                    accuracy_ratio: 0.65,
                    ammo_fraction: 0.85,
                },
                PlayerTelemetry {
                    hp_fraction: 0.50,
                    recent_damage_taken: 0.45,
                    recent_kills: 4,
                    accuracy_ratio: 0.50,
                    ammo_fraction: 0.45,
                },
                PlayerTelemetry {
                    hp_fraction: 0.20,
                    recent_damage_taken: 0.80,
                    recent_kills: 2,
                    accuracy_ratio: 0.30,
                    ammo_fraction: 0.20,
                },
            ];

            for (i, telemetry) in telemetry_steps.iter().enumerate() {
                for step in 0..15 {
                    let t = (i * 15 + step) as f32 * 0.1;
                    let _ = dir.tick(0.1, telemetry);
                    let agent_id = (step % 6) as u32 + 1;
                    let _ = dir.request_token_with_callout(
                        agent_id,
                        CombatRoleToken::MeleeEngage,
                        4.0,
                        t,
                    );
                    if step % 5 == 4 {
                        dir.token_pool.release_token(agent_id, t);
                    }
                    hashes.push(dir.state_hash());
                }
            }
            (dir, hashes)
        };

        let (dir_a, hashes_a) = run_sequence();
        let (dir_b, hashes_b) = run_sequence();

        assert_eq!(hashes_a, hashes_b);
        assert_eq!(dir_a.state_hash(), dir_b.state_hash());

        // Rollback snapshot + replay produces the exact same state hash.
        let mut dir_rollback = EncounterPacingDirector::default();
        let telemetry = PlayerTelemetry {
            hp_fraction: 0.60,
            recent_damage_taken: 0.35,
            recent_kills: 3,
            accuracy_ratio: 0.55,
            ammo_fraction: 0.60,
        };
        for _ in 0..10 {
            let _ = dir_rollback.tick(0.1, &telemetry);
        }
        let snapshot = dir_rollback.clone();
        let snap_hash = snapshot.state_hash();

        for _ in 0..10 {
            let _ = dir_rollback.tick(0.1, &telemetry);
        }
        let after_first_run = dir_rollback.state_hash();
        assert_ne!(snap_hash, after_first_run);

        // Restore snapshot and replay identical inputs.
        dir_rollback = snapshot;
        assert_eq!(dir_rollback.state_hash(), snap_hash);
        for _ in 0..10 {
            let _ = dir_rollback.tick(0.1, &telemetry);
        }
        assert_eq!(dir_rollback.state_hash(), after_first_run);
    }

    #[test]
    fn squad_callout_enforces_global_bark_cooldown() {
        let mut director = EncounterPacingDirector::default();
        let first = director.try_emit_callout(
            1,
            CombatRoleToken::FlankLeft,
            CombatRoleToken::FlankLeft.default_callout_tag(),
            1.0,
        );
        assert!(first.is_some());
        assert_eq!(first.unwrap().message_tag, "squad.flank_left");

        // Second NPC trying to bark 0.5s later is suppressed so NPCs never talk over each other.
        let suppressed = director.try_emit_callout(
            2,
            CombatRoleToken::SuppressRanged,
            CombatRoleToken::SuppressRanged.default_callout_tag(),
            1.5,
        );
        assert!(suppressed.is_none());

        // Once global bark cooldown (2.5s) elapses, the next callout succeeds.
        let allowed = director.try_emit_callout(
            2,
            CombatRoleToken::SuppressRanged,
            CombatRoleToken::SuppressRanged.default_callout_tag(),
            3.6,
        );
        assert!(allowed.is_some());
        assert_eq!(allowed.unwrap().speaker_id, 2);
    }
}
