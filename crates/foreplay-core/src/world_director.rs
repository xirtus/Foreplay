//! World Director 4-Tier NPC/Actor Streaming & LOD Simulation (`foreplay-core::world_director`).
//!
//! Clean-room, lock-free, deterministic 4-tier simulation manager designed to eliminate
//! common open-world streaming flaws:
//! - **Multi-observer support:** Every player/spectator/camera observer contributes to tier
//!   selection (minimum effective distance across all observers), enabling split-screen,
//!   co-op, and dedicated-server worlds without single-player assumptions.
//! - **Zero off-thread NavMesh UB & zero mutex stalls:** All state lives in deterministic
//!   `BTreeMap` storage updated in a single lock-free tick pass; Tier 3 background actors
//!   advance along pure mathematical spline/schedule paths with no NavMesh queries.
//! - **Hysteresis anti-thrashing:** Each tier boundary enforces `promote_radius < demote_radius`
//!   plus frustum-cone scaling so actors hovering near a boundary never oscillate.
//! - **Non-destructive persistence:** Custom actor state (`persistent_state`) and schedules
//!   survive tier demotions, promotions, and `WorldDirectorSnapshot` save/restore intact.

use bevy_ecs::prelude::Resource;
use bevy_math::Vec3;
use foreplay_ir::{FeelSpecKnob, IrValue};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Simulation fidelity tier for a directed actor.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
#[repr(u8)]
pub enum DirectorTier {
    /// Full physics, AI, skeletal animation, and ECS simulation every tick.
    Tier0FullActive = 0,
    /// Throttled animation and AI update cadence.
    Tier1ThrottledAnim = 1,
    /// GPU-instanced crowd proxy mesh with lightweight kinematic movement.
    Tier2InstancedProxy = 2,
    /// Far-field / off-screen deterministic mathematical schedule simulation.
    Tier3BackgroundSim = 3,
}

impl DirectorTier {
    /// Returns the numeric tier index (`0..=3`).
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    /// Returns `true` if actors in this tier should be rendered (Tiers 0, 1, and 2).
    #[must_use]
    pub const fn is_rendered(self) -> bool {
        !matches!(self, Self::Tier3BackgroundSim)
    }

    /// Returns `true` if `self` is higher fidelity than `other` (numerically smaller tier).
    #[must_use]
    pub const fn is_higher_fidelity_than(self, other: Self) -> bool {
        (self as u8) < (other as u8)
    }
}

/// Distance hysteresis band enforcing `promote_radius < demote_radius` to prevent tier thrashing.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TierHysteresisBand {
    /// Effective distance at or below which an actor promotes into this tier.
    pub promote_radius: f32,
    /// Effective distance above which an actor demotes out of this tier.
    pub demote_radius: f32,
}

impl TierHysteresisBand {
    /// Creates a validated hysteresis band, guaranteeing `promote_radius < demote_radius`.
    #[must_use]
    pub fn new(promote_radius: f32, demote_radius: f32) -> Self {
        let promote = promote_radius.max(0.0);
        let demote = demote_radius.max(promote + 0.01);
        Self {
            promote_radius: promote,
            demote_radius: demote,
        }
    }
}

/// Tuning configuration for [`WorldDirector`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct WorldDirectorConfig {
    /// Hysteresis band for [`DirectorTier::Tier0FullActive`].
    pub tier0: TierHysteresisBand,
    /// Hysteresis band for [`DirectorTier::Tier1ThrottledAnim`].
    pub tier1: TierHysteresisBand,
    /// Hysteresis band for [`DirectorTier::Tier2InstancedProxy`].
    pub tier2: TierHysteresisBand,
    /// Cosine of the observer frustum half-angle cone (default: `cos(55°)` ≈ `0.5736`).
    pub frustum_fov_cos: f32,
    /// Distance multiplier applied when an actor is outside every observer's frustum cone.
    pub out_of_frustum_distance_scale: f32,
    /// Maximum number of actor promotions allowed per tick (frame-budget guard).
    pub max_promotions_per_tick: usize,
    /// Maximum number of actor demotions allowed per tick (frame-budget guard).
    pub max_demotions_per_tick: usize,
    /// Tick cadence interval for Tier 1 actors (e.g., `2` = every 2nd tick).
    pub tier1_tick_interval: u32,
    /// Tick cadence interval for Tier 2 actors (e.g., `4` = every 4th tick).
    pub tier2_tick_interval: u32,
    /// Tick cadence interval for Tier 3 background actors (e.g., `8` = every 8th tick).
    pub tier3_tick_interval: u32,
}

impl Default for WorldDirectorConfig {
    fn default() -> Self {
        Self {
            tier0: TierHysteresisBand::new(35.0, 45.0),
            tier1: TierHysteresisBand::new(90.0, 110.0),
            tier2: TierHysteresisBand::new(220.0, 260.0),
            frustum_fov_cos: 55.0_f32.to_radians().cos(),
            out_of_frustum_distance_scale: 1.45,
            max_promotions_per_tick: 64,
            max_demotions_per_tick: 128,
            tier1_tick_interval: 2,
            tier2_tick_interval: 4,
            tier3_tick_interval: 8,
        }
    }
}

impl WorldDirectorConfig {
    /// Returns live-tunable `FeelSpecKnob` definitions for editor/AI inspection.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "world_director.tier0_promote_radius".into(),
                intent: "Distance at which actors promote into Tier 0 full simulation".into(),
                unit: "m".into(),
                min: 5.0,
                max: 200.0,
                default_value: f64::from(self.tier0.promote_radius),
            },
            FeelSpecKnob {
                key: "world_director.tier0_demote_radius".into(),
                intent: "Distance at which Tier 0 actors demote to Tier 1 (hysteresis outer bound)"
                    .into(),
                unit: "m".into(),
                min: 10.0,
                max: 250.0,
                default_value: f64::from(self.tier0.demote_radius),
            },
            FeelSpecKnob {
                key: "world_director.tier1_promote_radius".into(),
                intent: "Distance at which actors promote into Tier 1 throttled animation".into(),
                unit: "m".into(),
                min: 20.0,
                max: 400.0,
                default_value: f64::from(self.tier1.promote_radius),
            },
            FeelSpecKnob {
                key: "world_director.tier1_demote_radius".into(),
                intent: "Distance at which Tier 1 actors demote to Tier 2 instanced proxies".into(),
                unit: "m".into(),
                min: 25.0,
                max: 450.0,
                default_value: f64::from(self.tier1.demote_radius),
            },
            FeelSpecKnob {
                key: "world_director.tier2_promote_radius".into(),
                intent: "Distance at which background actors promote into Tier 2 instanced proxies"
                    .into(),
                unit: "m".into(),
                min: 50.0,
                max: 1000.0,
                default_value: f64::from(self.tier2.promote_radius),
            },
            FeelSpecKnob {
                key: "world_director.tier2_demote_radius".into(),
                intent: "Distance at which Tier 2 proxies demote to Tier 3 background sim".into(),
                unit: "m".into(),
                min: 60.0,
                max: 1200.0,
                default_value: f64::from(self.tier2.demote_radius),
            },
            FeelSpecKnob {
                key: "world_director.out_of_frustum_distance_scale".into(),
                intent: "Effective distance multiplier for actors outside all observer frustums"
                    .into(),
                unit: "x".into(),
                min: 1.0,
                max: 4.0,
                default_value: f64::from(self.out_of_frustum_distance_scale),
            },
            FeelSpecKnob {
                key: "world_director.max_promotions_per_tick".into(),
                intent: "Per-tick streaming budget cap for tier promotions".into(),
                unit: "actors/tick".into(),
                min: 1.0,
                max: 1024.0,
                default_value: self.max_promotions_per_tick as f64,
            },
        ]
    }

    /// Returns the tick interval for a given tier (always >= 1).
    #[must_use]
    pub fn tick_interval(&self, tier: DirectorTier) -> u64 {
        match tier {
            DirectorTier::Tier0FullActive => 1,
            DirectorTier::Tier1ThrottledAnim => u64::from(self.tier1_tick_interval.max(1)),
            DirectorTier::Tier2InstancedProxy => u64::from(self.tier2_tick_interval.max(1)),
            DirectorTier::Tier3BackgroundSim => u64::from(self.tier3_tick_interval.max(1)),
        }
    }
}

/// An active player, camera, or spectator observer driving streaming LOD tiers.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct DirectorObserver {
    /// Unique observer identifier (e.g., player slot or network peer ID).
    pub id: u32,
    /// World-space observer position.
    pub position: Vec3,
    /// Unit-length forward look direction for frustum-cone evaluation.
    pub forward: Vec3,
    /// Attention weight (`1.0` = standard; `> 1.0` expands effective streaming radii).
    pub priority_weight: f32,
}

impl DirectorObserver {
    /// Creates an observer with a safely normalized forward vector and default weight `1.0`.
    #[must_use]
    pub fn new(id: u32, position: Vec3, forward: Vec3) -> Self {
        let dir = if forward.length_squared() > 1e-8 {
            forward.normalize()
        } else {
            -Vec3::Z
        };
        Self {
            id,
            position,
            forward: dir,
            priority_weight: 1.0,
        }
    }

    /// Builder helper to customize `priority_weight`.
    #[must_use]
    pub fn with_priority_weight(mut self, weight: f32) -> Self {
        self.priority_weight = weight.max(0.01);
        self
    }
}

/// Looping behavior for a [`BackgroundSchedule`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum ScheduleLoopMode {
    /// Stop at the final waypoint.
    Clamp,
    /// Wrap from the final waypoint back to the first waypoint.
    Loop,
    /// Reverse direction upon reaching either endpoint.
    PingPong,
}

/// Deterministic waypoint spline/schedule used for Tier 3 background progression
/// without touching any NavMesh or physics world.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct BackgroundSchedule {
    /// Ordered world-space waypoints forming the path.
    pub waypoints: Vec<Vec3>,
    /// Travel speed along the path in meters per second.
    pub speed: f32,
    /// Looping mode at path endpoints.
    pub loop_mode: ScheduleLoopMode,
    /// Current deterministic distance cursor along the path.
    pub distance_along_path: f32,
    /// Travel direction (`+1.0` forward, `-1.0` reverse for `PingPong`).
    pub direction_sign: f32,
}

impl BackgroundSchedule {
    /// Creates a new background schedule starting at distance `0.0`.
    #[must_use]
    pub fn new(waypoints: Vec<Vec3>, speed: f32, loop_mode: ScheduleLoopMode) -> Self {
        Self {
            waypoints,
            speed: speed.max(0.0),
            loop_mode,
            distance_along_path: 0.0,
            direction_sign: 1.0,
        }
    }

    /// Computes total path length in meters (including closing segment if `Loop`).
    #[must_use]
    pub fn total_length(&self) -> f32 {
        let n = self.waypoints.len();
        if n < 2 {
            return 0.0;
        }
        let mut total = 0.0_f32;
        for i in 0..(n - 1) {
            total += self.waypoints[i].distance(self.waypoints[i + 1]);
        }
        if self.loop_mode == ScheduleLoopMode::Loop {
            total += self.waypoints[n - 1].distance(self.waypoints[0]);
        }
        total
    }

    /// Advances the schedule deterministically by `dt` seconds and returns `(position, velocity)`.
    pub fn advance(&mut self, dt: f32) -> (Vec3, Vec3) {
        let total = self.total_length();
        if self.waypoints.is_empty() {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        if total <= 1e-5 || dt <= 0.0 || self.speed <= 0.0 {
            return (self.sample().0, Vec3::ZERO);
        }

        let delta = self.speed * dt * self.direction_sign;
        let mut next_dist = self.distance_along_path + delta;

        match self.loop_mode {
            ScheduleLoopMode::Clamp => {
                next_dist = next_dist.clamp(0.0, total);
                self.distance_along_path = next_dist;
            }
            ScheduleLoopMode::Loop => {
                self.distance_along_path = next_dist.rem_euclid(total);
            }
            ScheduleLoopMode::PingPong => {
                // Reflect deterministically across [0, total] even for large dt steps.
                let period = 2.0 * total;
                let wrapped = next_dist.rem_euclid(period);
                if wrapped <= total {
                    self.distance_along_path = wrapped;
                    self.direction_sign = 1.0;
                } else {
                    self.distance_along_path = period - wrapped;
                    self.direction_sign = -1.0;
                }
            }
        }

        self.sample()
    }

    /// Samples `(position, velocity)` at the current `distance_along_path`.
    #[must_use]
    pub fn sample(&self) -> (Vec3, Vec3) {
        let n = self.waypoints.len();
        if n == 0 {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        if n == 1 {
            return (self.waypoints[0], Vec3::ZERO);
        }

        let segment_count = if self.loop_mode == ScheduleLoopMode::Loop {
            n
        } else {
            n - 1
        };

        let mut remaining = self.distance_along_path.max(0.0);
        for i in 0..segment_count {
            let a = self.waypoints[i];
            let b = self.waypoints[(i + 1) % n];
            let seg_len = a.distance(b);
            if seg_len <= 1e-6 {
                continue;
            }
            if remaining <= seg_len || i + 1 == segment_count {
                let t = (remaining / seg_len).clamp(0.0, 1.0);
                let pos = a.lerp(b, t);
                let dir = (b - a) / seg_len;
                let vel = if self.loop_mode == ScheduleLoopMode::Clamp
                    && self.distance_along_path >= self.total_length() - 1e-5
                {
                    Vec3::ZERO
                } else {
                    dir * (self.speed * self.direction_sign)
                };
                return (pos, vel);
            }
            remaining -= seg_len;
        }

        (self.waypoints[n - 1], Vec3::ZERO)
    }
}

/// Stable identifier for an actor managed by [`WorldDirector`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct DirectedActorId(pub u64);

/// State of an NPC or world actor managed across all 4 simulation tiers.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct DirectedActor {
    /// Unique actor identifier.
    pub id: DirectedActorId,
    /// Archetype / prefab tag (e.g. `"villager"`, `"skater_npc"`, `"patrol_guard"`).
    pub archetype: String,
    /// Current world-space position.
    pub position: Vec3,
    /// Current world-space linear velocity.
    pub velocity: Vec3,
    /// Facing yaw angle in radians.
    pub yaw: f32,
    /// Active simulation tier.
    pub tier: DirectorTier,
    /// Optional tier override (e.g., pin quest/boss NPCs to `Tier0FullActive`).
    pub pinned_tier: Option<DirectorTier>,
    /// Optional deterministic background schedule used during far-field simulation.
    pub schedule: Option<BackgroundSchedule>,
    /// Non-destructive persistent gameplay properties (HP, quest flags, inventory seeds, etc.).
    pub persistent_state: BTreeMap<String, IrValue>,
    /// Tick index when this actor was last simulated.
    pub last_sim_tick: u64,
    /// Accumulated elapsed time since this actor's last simulated tick.
    pub accumulated_dt: f32,
}

impl DirectedActor {
    /// Creates a new actor initialized in [`DirectorTier::Tier3BackgroundSim`].
    #[must_use]
    pub fn new(
        id: DirectedActorId,
        archetype: impl Into<String>,
        position: Vec3,
        schedule: Option<BackgroundSchedule>,
    ) -> Self {
        Self {
            id,
            archetype: archetype.into(),
            position,
            velocity: Vec3::ZERO,
            yaw: 0.0,
            tier: DirectorTier::Tier3BackgroundSim,
            pinned_tier: None,
            schedule,
            persistent_state: BTreeMap::new(),
            last_sim_tick: 0,
            accumulated_dt: 0.0,
        }
    }
}

/// Record of an actor transitioning between two simulation tiers.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct TierTransitionEvent {
    /// Actor that transitioned.
    pub actor_id: DirectedActorId,
    /// Previous tier.
    pub from: DirectorTier,
    /// New tier.
    pub to: DirectorTier,
    /// Director tick on which the transition occurred.
    pub tick: u64,
}

/// Summary telemetry produced by [`WorldDirector::step`].
#[derive(Clone, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct DirectorTickReport {
    /// Tick counter after stepping.
    pub tick: u64,
    /// Total actor counts per tier `[Tier0, Tier1, Tier2, Tier3]`.
    pub tier_counts: [usize; 4],
    /// Tier transitions executed on this tick.
    pub transitions: Vec<TierTransitionEvent>,
    /// Number of actors simulated per tier on this tick.
    pub simulated_per_tier: [usize; 4],
}

/// Non-destructive, serializable snapshot of the entire [`WorldDirector`] state.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct WorldDirectorSnapshot {
    /// Director configuration at capture time.
    pub config: WorldDirectorConfig,
    /// Director tick counter at capture time.
    pub tick: u64,
    /// Next actor ID generator state.
    pub next_actor_id: u64,
    /// Complete actor map including schedules and `persistent_state`.
    pub actors: BTreeMap<DirectedActorId, DirectedActor>,
}

/// Lock-free, deterministic 4-tier NPC/actor streaming and LOD director.
#[derive(Resource, Clone, PartialEq, Debug)]
pub struct WorldDirector {
    config: WorldDirectorConfig,
    tick: u64,
    next_actor_id: u64,
    actors: BTreeMap<DirectedActorId, DirectedActor>,
}

impl Default for WorldDirector {
    fn default() -> Self {
        Self::new(WorldDirectorConfig::default())
    }
}

impl WorldDirector {
    /// Creates a new empty `WorldDirector` with the given configuration.
    #[must_use]
    pub fn new(config: WorldDirectorConfig) -> Self {
        Self {
            config,
            tick: 0,
            next_actor_id: 1,
            actors: BTreeMap::new(),
        }
    }

    /// Returns a reference to the current configuration.
    #[must_use]
    pub fn config(&self) -> &WorldDirectorConfig {
        &self.config
    }

    /// Returns a mutable reference to the current configuration.
    pub fn config_mut(&mut self) -> &mut WorldDirectorConfig {
        &mut self.config
    }

    /// Returns the current simulation tick count.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Exports `FeelSpecKnob` metadata for live tuning in the Foreplay editor or AI harness.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        self.config.to_feel_spec_knobs()
    }

    /// Spawns and registers a new directed actor, returning its assigned [`DirectedActorId`].
    pub fn spawn_actor(
        &mut self,
        archetype: impl Into<String>,
        position: Vec3,
        schedule: Option<BackgroundSchedule>,
    ) -> DirectedActorId {
        let id = DirectedActorId(self.next_actor_id);
        self.next_actor_id = self.next_actor_id.saturating_add(1);
        let actor = DirectedActor::new(id, archetype, position, schedule);
        self.actors.insert(id, actor);
        id
    }

    /// Registers a pre-constructed actor (updating `next_actor_id` to stay collision-free).
    pub fn register_actor(&mut self, actor: DirectedActor) -> DirectedActorId {
        let id = actor.id;
        if id.0 >= self.next_actor_id {
            self.next_actor_id = id.0.saturating_add(1);
        }
        self.actors.insert(id, actor);
        id
    }

    /// Removes an actor from the director.
    pub fn remove_actor(&mut self, id: DirectedActorId) -> Option<DirectedActor> {
        self.actors.remove(&id)
    }

    /// Looks up an actor by ID.
    #[must_use]
    pub fn actor(&self, id: DirectedActorId) -> Option<&DirectedActor> {
        self.actors.get(&id)
    }

    /// Mutably looks up an actor by ID.
    pub fn actor_mut(&mut self, id: DirectedActorId) -> Option<&mut DirectedActor> {
        self.actors.get_mut(&id)
    }

    /// Returns the total number of registered actors.
    #[must_use]
    pub fn actor_count(&self) -> usize {
        self.actors.len()
    }

    /// Returns all actor IDs currently assigned to `tier` in deterministic ascending ID order.
    #[must_use]
    pub fn actors_in_tier(&self, tier: DirectorTier) -> Vec<DirectedActorId> {
        self.actors
            .values()
            .filter(|a| a.tier == tier)
            .map(|a| a.id)
            .collect()
    }

    /// Returns `[tier0, tier1, tier2, tier3]` actor counts.
    #[must_use]
    pub fn tier_counts(&self) -> [usize; 4] {
        let mut counts = [0usize; 4];
        for actor in self.actors.values() {
            counts[actor.tier.as_usize()] += 1;
        }
        counts
    }

    /// Computes the minimum effective distance from `actor_pos` across all active observers,
    /// incorporating frustum-cone scaling and observer priority weights.
    #[must_use]
    pub fn effective_distance(&self, actor_pos: Vec3, observers: &[DirectorObserver]) -> f32 {
        if observers.is_empty() {
            return f32::INFINITY;
        }
        let mut best = f32::INFINITY;
        let out_scale = self.config.out_of_frustum_distance_scale.max(1.0);
        for obs in observers {
            let to_actor = actor_pos - obs.position;
            let raw_dist = to_actor.length();
            let in_frustum = if raw_dist > 1e-4 {
                let dir = to_actor / raw_dist;
                dir.dot(obs.forward) >= self.config.frustum_fov_cos
            } else {
                true
            };
            let frustum_scale = if in_frustum { 1.0 } else { out_scale };
            let eff = (raw_dist * frustum_scale) / obs.priority_weight.max(0.01);
            if eff < best {
                best = eff;
            }
        }
        best
    }

    /// Evaluates the next tier for an actor given its current tier and effective observer distance,
    /// enforcing hysteresis (`promote_radius < demote_radius`) on every boundary.
    #[must_use]
    pub fn evaluate_target_tier(&self, current: DirectorTier, effective_dist: f32) -> DirectorTier {
        let t0 = self.config.tier0;
        let t1 = self.config.tier1;
        let t2 = self.config.tier2;

        match current {
            DirectorTier::Tier0FullActive => {
                if effective_dist <= t0.demote_radius {
                    DirectorTier::Tier0FullActive
                } else if effective_dist <= t1.demote_radius {
                    DirectorTier::Tier1ThrottledAnim
                } else if effective_dist <= t2.demote_radius {
                    DirectorTier::Tier2InstancedProxy
                } else {
                    DirectorTier::Tier3BackgroundSim
                }
            }
            DirectorTier::Tier1ThrottledAnim => {
                if effective_dist <= t0.promote_radius {
                    DirectorTier::Tier0FullActive
                } else if effective_dist <= t1.demote_radius {
                    DirectorTier::Tier1ThrottledAnim
                } else if effective_dist <= t2.demote_radius {
                    DirectorTier::Tier2InstancedProxy
                } else {
                    DirectorTier::Tier3BackgroundSim
                }
            }
            DirectorTier::Tier2InstancedProxy => {
                if effective_dist <= t0.promote_radius {
                    DirectorTier::Tier0FullActive
                } else if effective_dist <= t1.promote_radius {
                    DirectorTier::Tier1ThrottledAnim
                } else if effective_dist <= t2.demote_radius {
                    DirectorTier::Tier2InstancedProxy
                } else {
                    DirectorTier::Tier3BackgroundSim
                }
            }
            DirectorTier::Tier3BackgroundSim => {
                if effective_dist <= t0.promote_radius {
                    DirectorTier::Tier0FullActive
                } else if effective_dist <= t1.promote_radius {
                    DirectorTier::Tier1ThrottledAnim
                } else if effective_dist <= t2.promote_radius {
                    DirectorTier::Tier2InstancedProxy
                } else {
                    DirectorTier::Tier3BackgroundSim
                }
            }
        }
    }

    /// Advances the entire director by one deterministic tick of `dt` seconds.
    ///
    /// 1. Evaluates multi-observer distance + frustum hysteresis for every actor.
    /// 2. Applies promotions/demotions within the configured per-tick streaming budget.
    /// 3. Advances actors on their tier-appropriate staggered cadence, progressing
    ///    `BackgroundSchedule` deterministically without mutating or losing `persistent_state`.
    pub fn step(&mut self, observers: &[DirectorObserver], dt: f32) -> DirectorTickReport {
        self.tick = self.tick.saturating_add(1);
        let current_tick = self.tick;
        let dt = dt.max(0.0);

        let mut transitions = Vec::new();
        let mut promotions_used = 0usize;
        let mut demotions_used = 0usize;
        let mut tier_counts = [0usize; 4];
        let mut simulated_per_tier = [0usize; 4];

        let max_promotions = self.config.max_promotions_per_tick;
        let max_demotions = self.config.max_demotions_per_tick;

        // Pass 1: Evaluate tier transitions deterministically in BTreeMap key order.
        let ids: Vec<DirectedActorId> = self.actors.keys().copied().collect();
        for id in ids {
            let (pos, current_tier, pinned_tier) = {
                let actor = &self.actors[&id];
                (actor.position, actor.tier, actor.pinned_tier)
            };

            let target_tier = if let Some(pinned) = pinned_tier {
                pinned
            } else {
                let eff_dist = self.effective_distance(pos, observers);
                self.evaluate_target_tier(current_tier, eff_dist)
            };

            let new_tier = if target_tier == current_tier {
                current_tier
            } else if target_tier.is_higher_fidelity_than(current_tier) {
                if promotions_used < max_promotions {
                    promotions_used += 1;
                    transitions.push(TierTransitionEvent {
                        actor_id: id,
                        from: current_tier,
                        to: target_tier,
                        tick: current_tick,
                    });
                    target_tier
                } else {
                    current_tier
                }
            } else if demotions_used < max_demotions {
                demotions_used += 1;
                transitions.push(TierTransitionEvent {
                    actor_id: id,
                    from: current_tier,
                    to: target_tier,
                    tick: current_tick,
                });
                target_tier
            } else {
                current_tier
            };

            let interval = self.config.tick_interval(new_tier);
            let actor = self.actors.get_mut(&id).expect("actor ID from keys");
            actor.tier = new_tier;
            actor.accumulated_dt += dt;
            tier_counts[new_tier.as_usize()] += 1;

            // Deterministic staggered cadence so throttled actors distribute evenly across frames.
            let should_sim = (current_tick.wrapping_add(id.0)) % interval == 0;
            if should_sim {
                let step_dt = actor.accumulated_dt;
                if let Some(schedule) = actor.schedule.as_mut() {
                    let (new_pos, new_vel) = schedule.advance(step_dt);
                    actor.position = new_pos;
                    actor.velocity = new_vel;
                    if new_vel.x.abs() > 1e-5 || new_vel.z.abs() > 1e-5 {
                        actor.yaw = new_vel.x.atan2(new_vel.z);
                    }
                }
                actor.accumulated_dt = 0.0;
                actor.last_sim_tick = current_tick;
                simulated_per_tier[new_tier.as_usize()] += 1;
            }
        }

        DirectorTickReport {
            tick: current_tick,
            tier_counts,
            transitions,
            simulated_per_tier,
        }
    }

    /// Captures a non-destructive snapshot of the director's complete state.
    #[must_use]
    pub fn capture_snapshot(&self) -> WorldDirectorSnapshot {
        WorldDirectorSnapshot {
            config: self.config.clone(),
            tick: self.tick,
            next_actor_id: self.next_actor_id,
            actors: self.actors.clone(),
        }
    }

    /// Restores the director from a previously captured snapshot.
    pub fn restore_snapshot(&mut self, snapshot: WorldDirectorSnapshot) {
        self.config = snapshot.config;
        self.tick = snapshot.tick;
        self.next_actor_id = snapshot.next_actor_id;
        self.actors = snapshot.actors;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_tier_hysteresis_prevents_boundary_thrashing() {
        let mut director = WorldDirector::new(WorldDirectorConfig::default());
        let id = director.spawn_actor("villager", Vec3::new(0.0, 0.0, -40.0), None);

        // Observer looking straight at the actor along -Z.
        // Tier0 band is [promote=35, demote=45].
        let obs_origin = DirectorObserver::new(1, Vec3::ZERO, -Vec3::Z);

        // Actor starts in Tier3 at 40m -> promotes to Tier1 (40 <= 90, but > 35).
        director.step(&[obs_origin], 1.0 / 60.0);
        assert_eq!(
            director.actor(id).unwrap().tier,
            DirectorTier::Tier1ThrottledAnim
        );

        // Move observer closer so distance is 34m (<= 35m promote_radius) -> promotes to Tier0.
        let obs_close = DirectorObserver::new(1, Vec3::new(0.0, 0.0, -6.0), -Vec3::Z);
        director.step(&[obs_close], 1.0 / 60.0);
        assert_eq!(
            director.actor(id).unwrap().tier,
            DirectorTier::Tier0FullActive
        );

        // Step back to 40m (inside hysteresis band [35, 45]) -> MUST stay Tier0 (no thrashing!).
        director.step(&[obs_origin], 1.0 / 60.0);
        assert_eq!(
            director.actor(id).unwrap().tier,
            DirectorTier::Tier0FullActive
        );

        // Step back to 46m (> 45m demote_radius) -> demotes to Tier1.
        let obs_farther = DirectorObserver::new(1, Vec3::new(0.0, 0.0, 6.0), -Vec3::Z);
        director.step(&[obs_farther], 1.0 / 60.0);
        assert_eq!(
            director.actor(id).unwrap().tier,
            DirectorTier::Tier1ThrottledAnim
        );

        // Return to 40m -> MUST stay Tier1 (does not re-promote until <= 35m).
        director.step(&[obs_origin], 1.0 / 60.0);
        assert_eq!(
            director.actor(id).unwrap().tier,
            DirectorTier::Tier1ThrottledAnim
        );
    }

    #[test]
    fn multi_observer_and_frustum_cone_scaling() {
        let mut director = WorldDirector::new(WorldDirectorConfig::default());
        let id = director.spawn_actor("guard", Vec3::new(0.0, 0.0, -30.0), None);

        // Observer 1 is at origin facing AWAY (+Z). Raw distance = 30m, but out-of-frustum
        // scale (1.45) makes effective distance = 43.5m -> promotes only to Tier1, not Tier0.
        let obs1_away = DirectorObserver::new(1, Vec3::ZERO, Vec3::Z);
        director.step(&[obs1_away], 1.0 / 60.0);
        assert_eq!(
            director.actor(id).unwrap().tier,
            DirectorTier::Tier1ThrottledAnim
        );

        // Add Observer 2 (co-op player) nearby looking at the guard -> promotes to Tier0!
        let obs2_looking = DirectorObserver::new(2, Vec3::new(0.0, 0.0, -10.0), -Vec3::Z);
        director.step(&[obs1_away, obs2_looking], 1.0 / 60.0);
        assert_eq!(
            director.actor(id).unwrap().tier,
            DirectorTier::Tier0FullActive
        );

        // Remove Observer 2 and move Observer 1 far away (300m) -> demotes to Tier3.
        let obs1_far = DirectorObserver::new(1, Vec3::new(0.0, 0.0, 270.0), -Vec3::Z);
        director.step(&[obs1_far], 1.0 / 60.0);
        assert_eq!(
            director.actor(id).unwrap().tier,
            DirectorTier::Tier3BackgroundSim
        );
    }

    #[test]
    fn tier3_background_schedule_advances_deterministically() {
        let schedule = BackgroundSchedule::new(
            vec![
                Vec3::new(500.0, 0.0, 0.0),
                Vec3::new(520.0, 0.0, 0.0),
                Vec3::new(520.0, 0.0, 20.0),
            ],
            5.0,
            ScheduleLoopMode::PingPong,
        );

        let mut dir_a = WorldDirector::new(WorldDirectorConfig::default());
        let mut dir_b = WorldDirector::new(WorldDirectorConfig::default());
        let id_a = dir_a.spawn_actor(
            "caravan",
            Vec3::new(500.0, 0.0, 0.0),
            Some(schedule.clone()),
        );
        let id_b = dir_b.spawn_actor("caravan", Vec3::new(500.0, 0.0, 0.0), Some(schedule));

        let observer = DirectorObserver::new(1, Vec3::ZERO, -Vec3::Z);

        // Step 80 ticks at 0.1s = 8.0s total. At 5 m/s -> 40m total distance (reaches end of path).
        for _ in 0..80 {
            dir_a.step(&[observer], 0.1);
            dir_b.step(&[observer], 0.1);
        }

        let actor_a = dir_a.actor(id_a).unwrap();
        let actor_b = dir_b.actor(id_b).unwrap();
        assert_eq!(actor_a.tier, DirectorTier::Tier3BackgroundSim);
        assert_eq!(actor_a.position, actor_b.position);
        assert_eq!(actor_a.velocity, actor_b.velocity);
        // Should have progressed significantly along the path (close to (520, 0, 20)).
        assert!(actor_a.position.x > 515.0);
        assert!(actor_a.position.z > 10.0);
    }

    #[test]
    fn non_destructive_persistence_across_demotions_and_snapshot_restore() {
        let mut director = WorldDirector::new(WorldDirectorConfig::default());
        let id = director.spawn_actor("merchant", Vec3::new(0.0, 0.0, -10.0), None);
        {
            let actor = director.actor_mut(id).unwrap();
            actor.persistent_state.insert("hp".into(), IrValue::I64(87));
            actor.persistent_state.insert(
                "quest_stage".into(),
                IrValue::String("escort_complete".into()),
            );
        }

        let obs_near = DirectorObserver::new(1, Vec3::ZERO, -Vec3::Z);
        director.step(&[obs_near], 1.0 / 60.0);
        assert_eq!(
            director.actor(id).unwrap().tier,
            DirectorTier::Tier0FullActive
        );

        // Capture snapshot while in Tier0
        let snapshot = director.capture_snapshot();

        // Move observer 500m away -> demote to Tier3
        let obs_far = DirectorObserver::new(1, Vec3::new(0.0, 0.0, 500.0), -Vec3::Z);
        director.step(&[obs_far], 1.0 / 60.0);
        assert_eq!(
            director.actor(id).unwrap().tier,
            DirectorTier::Tier3BackgroundSim
        );

        // Persistent state must survive demotion intact!
        assert_eq!(
            director.actor(id).unwrap().persistent_state.get("hp"),
            Some(&IrValue::I64(87))
        );
        assert_eq!(
            director
                .actor(id)
                .unwrap()
                .persistent_state
                .get("quest_stage"),
            Some(&IrValue::String("escort_complete".into()))
        );

        // Mutate state & spawn extra actors, then restore snapshot
        director
            .actor_mut(id)
            .unwrap()
            .persistent_state
            .insert("hp".into(), IrValue::I64(1));
        director.spawn_actor("temp_bandit", Vec3::new(5.0, 0.0, 5.0), None);
        assert_eq!(director.actor_count(), 2);

        director.restore_snapshot(snapshot);
        assert_eq!(director.actor_count(), 1);
        assert_eq!(
            director.actor(id).unwrap().tier,
            DirectorTier::Tier0FullActive
        );
        assert_eq!(
            director.actor(id).unwrap().persistent_state.get("hp"),
            Some(&IrValue::I64(87))
        );
    }

    #[test]
    fn manages_thousands_of_actors_with_feel_spec_knobs() {
        let mut director = WorldDirector::new(WorldDirectorConfig {
            max_promotions_per_tick: 2048,
            max_demotions_per_tick: 2048,
            ..Default::default()
        });

        for i in 0..2_000_u32 {
            let z = -(i as f32) * 0.25;
            director.spawn_actor("crowd", Vec3::new(0.0, 0.0, z), None);
        }
        assert_eq!(director.actor_count(), 2_000);

        let obs = DirectorObserver::new(1, Vec3::ZERO, -Vec3::Z);
        let report = director.step(&[obs], 1.0 / 60.0);
        assert_eq!(report.tier_counts.iter().sum::<usize>(), 2_000);
        assert!(report.tier_counts[DirectorTier::Tier0FullActive.as_usize()] > 0);
        assert!(report.tier_counts[DirectorTier::Tier1ThrottledAnim.as_usize()] > 0);
        assert!(report.tier_counts[DirectorTier::Tier2InstancedProxy.as_usize()] > 0);
        assert!(report.tier_counts[DirectorTier::Tier3BackgroundSim.as_usize()] > 0);

        let knobs = director.to_feel_spec_knobs();
        assert!(knobs.len() >= 8);
        assert!(
            knobs
                .iter()
                .any(|k| k.key == "world_director.tier0_promote_radius")
        );
    }
}
