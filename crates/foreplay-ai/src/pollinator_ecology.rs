// SPDX-License-Identifier: MPL-2.0
//! Pollinator Ecology, Flora SmartObjects, Arbor ZoneGraph Lanes & Anemotaxis (`MPL-2.0`).
//!
//! Connects Foreplay's [`SmartObjectRegistry`], [`ZoneGraphTopology`], and [`FlockSimulation`]
//! (plus decoupled `SkyFlockSystem` impulse sync) to botanical ecosystems:
//! - [`FloraSmartObjectKind`]: `CanopyPerch`, `ForageFruit`, `NectarBloom`, `HollowDen`,
//!   `ShadeRest` slot templates with [`EcologySeason`] activity multipliers.
//! - [`ArborZoneGraphBuilder`]: Climbable bough and fallen-log river-bridge lanes inside
//!   [`ZoneGraphTopology`] with admissible A\* routing.
//! - [`PollinatorAnemotaxisState`]: Deterministic `Cruise -> CastPlume -> UpwindZigzag ->
//!   NectarLand -> AcousticFlush` state machine driven by LBM volatile scent plumes and
//!   acoustic disturbances.

use std::collections::BTreeMap;

use bevy_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::blackboard::EntityId;
use crate::flock::{FlockSimulation, FlockThreat};
use crate::serde_math;
use crate::statetree_smartobjects::{
    ClaimPriority, LaneDirection, LaneId, LaneLinkKind, SlotClaimHandle, SmartObjectClaimQuery,
    SmartObjectDef, SmartObjectId, SmartObjectRegistry, SmartObjectSlotTemplate, ZoneGraphTopology,
    ZoneLane,
};

// ============================================================================
// 1. Flora SmartObject Definitions & Seasonal Multipliers
// ============================================================================

/// Ecological interaction slot categories hosted by trees, shrubs, and wildflowers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FloraSmartObjectKind {
    /// Elevated branch perch for birds, squirrels, and resting insects.
    CanopyPerch,
    /// Ripening fruit/berry/acorn cluster for foraging fauna.
    ForageFruit,
    /// Volatile-emitting flower bloom attracting pollinators with nectar.
    NectarBloom,
    /// Hollow trunk cavity used for shelter, nesting, and winter denning.
    HollowDen,
    /// Cool shaded under-canopy rest patch during hot summer midday.
    ShadeRest,
}

impl FloraSmartObjectKind {
    /// Canonical `SmartObjectDef` identifier for this flora slot category.
    #[must_use]
    pub const fn def_id(self) -> &'static str {
        match self {
            Self::CanopyPerch => "flora.canopy_perch",
            Self::ForageFruit => "flora.forage_fruit",
            Self::NectarBloom => "flora.nectar_bloom",
            Self::HollowDen => "flora.hollow_den",
            Self::ShadeRest => "flora.shade_rest",
        }
    }

    /// Primary activity tag matched by [`SmartObjectClaimQuery`].
    #[must_use]
    pub const fn activity_tag(self) -> &'static str {
        match self {
            Self::CanopyPerch => "canopy_perch",
            Self::ForageFruit => "forage_fruit",
            Self::NectarBloom => "nectar_bloom",
            Self::HollowDen => "hollow_den",
            Self::ShadeRest => "shade_rest",
        }
    }

    /// Default slot kind identifier.
    #[must_use]
    pub const fn slot_kind(self) -> &'static str {
        match self {
            Self::CanopyPerch => "perch_bough",
            Self::ForageFruit => "fruit_cluster",
            Self::NectarBloom => "nectar_corolla",
            Self::HollowDen => "trunk_hollow",
            Self::ShadeRest => "shade_bed",
        }
    }

    /// Seasonal attraction/utility multiplier in `[0.0, 2.0]`.
    #[must_use]
    pub const fn seasonal_multiplier(self, season: EcologySeason) -> f32 {
        match (self, season) {
            // Canopy perches remain active year-round, slightly favored in nesting Spring/Summer.
            (Self::CanopyPerch, EcologySeason::Spring) => 1.15,
            (Self::CanopyPerch, EcologySeason::Summer) => 1.0,
            (Self::CanopyPerch, EcologySeason::Autumn) => 0.95,
            (Self::CanopyPerch, EcologySeason::Winter) => 0.70,

            // Forage fruit peaks in late Summer & Autumn mast season.
            (Self::ForageFruit, EcologySeason::Spring) => 0.35,
            (Self::ForageFruit, EcologySeason::Summer) => 1.15,
            (Self::ForageFruit, EcologySeason::Autumn) => 1.65,
            (Self::ForageFruit, EcologySeason::Winter) => 0.20,

            // Nectar blooms peak in Spring/Summer and go dormant in Winter.
            (Self::NectarBloom, EcologySeason::Spring) => 1.60,
            (Self::NectarBloom, EcologySeason::Summer) => 1.45,
            (Self::NectarBloom, EcologySeason::Autumn) => 0.45,
            (Self::NectarBloom, EcologySeason::Winter) => 0.0,

            // Hollow dens spike in Autumn/Winter shelter-seeking.
            (Self::HollowDen, EcologySeason::Spring) => 0.85,
            (Self::HollowDen, EcologySeason::Summer) => 0.65,
            (Self::HollowDen, EcologySeason::Autumn) => 1.25,
            (Self::HollowDen, EcologySeason::Winter) => 1.75,

            // Shade rest peaks during hot Summer days.
            (Self::ShadeRest, EcologySeason::Spring) => 0.70,
            (Self::ShadeRest, EcologySeason::Summer) => 1.60,
            (Self::ShadeRest, EcologySeason::Autumn) => 0.55,
            (Self::ShadeRest, EcologySeason::Winter) => 0.15,
        }
    }
}

/// Phenological season governing flora SmartObject weights and bloom nectar availability.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum EcologySeason {
    #[default]
    Spring,
    Summer,
    Autumn,
    Winter,
}

/// Build a reusable [`SmartObjectDef`] for a given [`FloraSmartObjectKind`] with `slot_offsets`.
#[must_use]
pub fn build_flora_smart_object_def(
    kind: FloraSmartObjectKind,
    slot_offsets: &[Vec3],
) -> SmartObjectDef {
    let mut def = SmartObjectDef::new(kind.def_id()).with_activity_tag(kind.activity_tag());
    if slot_offsets.is_empty() {
        def = def.with_slot(
            SmartObjectSlotTemplate::new("slot_0", kind.slot_kind(), Vec3::ZERO)
                .with_activity_tag(kind.activity_tag())
                .with_reservation_ttl_ticks(180),
        );
    } else {
        for (idx, &offset) in slot_offsets.iter().enumerate() {
            def = def.with_slot(
                SmartObjectSlotTemplate::new(format!("slot_{idx}"), kind.slot_kind(), offset)
                    .with_activity_tag(kind.activity_tag())
                    .with_reservation_ttl_ticks(180),
            );
        }
    }
    def
}

/// Per-instance ecological metadata attached to a flora [`SmartObjectId`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloraInstanceMeta {
    pub object_id: SmartObjectId,
    pub kind: FloraSmartObjectKind,
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    /// Remaining nectar/fruit resource in `[0.0, 1.0]`.
    pub resource_level: f32,
    /// Volatile floral scent emission strength in `[0.0, 1.0]`.
    pub scent_emission: f32,
}

/// Seasonal flora SmartObject registry wrapping [`SmartObjectRegistry`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloraSmartObjectRegistry {
    pub season: EcologySeason,
    pub registry: SmartObjectRegistry,
    pub flora_meta: BTreeMap<SmartObjectId, FloraInstanceMeta>,
}

impl Default for FloraSmartObjectRegistry {
    fn default() -> Self {
        Self::new(EcologySeason::Spring)
    }
}

impl FloraSmartObjectRegistry {
    /// Construct a flora registry pre-populated with all 5 canonical flora [`SmartObjectDef`]s.
    #[must_use]
    pub fn new(season: EcologySeason) -> Self {
        let mut registry = SmartObjectRegistry::new();
        for kind in [
            FloraSmartObjectKind::CanopyPerch,
            FloraSmartObjectKind::ForageFruit,
            FloraSmartObjectKind::NectarBloom,
            FloraSmartObjectKind::HollowDen,
            FloraSmartObjectKind::ShadeRest,
        ] {
            registry.register_definition(build_flora_smart_object_def(kind, &[Vec3::ZERO]));
        }
        Self {
            season,
            registry,
            flora_meta: BTreeMap::new(),
        }
    }

    /// Spawn a world flora SmartObject instance and track its seasonal resource & scent state.
    pub fn spawn_flora(
        &mut self,
        kind: FloraSmartObjectKind,
        position: Vec3,
        rotation: Quat,
        initial_resource: f32,
    ) -> SmartObjectId {
        let id = self
            .registry
            .spawn_object(kind.def_id(), position, rotation)
            .expect("canonical flora def registered");
        let mult = kind.seasonal_multiplier(self.season);
        let enabled = mult > 0.01;
        let _ = self.registry.set_object_enabled(id, enabled);
        let res = initial_resource.clamp(0.0, 1.0);
        let scent = if kind == FloraSmartObjectKind::NectarBloom {
            (res * mult).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.flora_meta.insert(
            id,
            FloraInstanceMeta {
                object_id: id,
                kind,
                position,
                resource_level: res,
                scent_emission: scent,
            },
        );
        id
    }

    /// Update active season, automatically toggling winter-dormant blooms and refreshing scent.
    pub fn set_season(&mut self, season: EcologySeason) {
        self.season = season;
        let ids: Vec<SmartObjectId> = self.flora_meta.keys().copied().collect();
        for id in ids {
            if let Some(meta) = self.flora_meta.get_mut(&id) {
                let mult = meta.kind.seasonal_multiplier(season);
                let _ = self.registry.set_object_enabled(id, mult > 0.01);
                if meta.kind == FloraSmartObjectKind::NectarBloom {
                    meta.scent_emission = (meta.resource_level * mult).clamp(0.0, 1.0);
                }
            }
        }
    }

    /// Compute seasonal utility score for `kind` at `distance_m` given current season & resource.
    #[must_use]
    pub fn score_flora(&self, object_id: SmartObjectId, query_pos: Vec3) -> f32 {
        let Some(meta) = self.flora_meta.get(&object_id) else {
            return 0.0;
        };
        let mult = meta.kind.seasonal_multiplier(self.season);
        let dist = meta.position.distance(query_pos).max(0.5);
        (mult * meta.resource_level.max(0.1)) / (1.0 + 0.08 * dist)
    }

    /// Atomically claim the best available flora slot of `kind` near `query_pos`.
    pub fn claim_flora_slot(
        &mut self,
        agent_id: EntityId,
        kind: FloraSmartObjectKind,
        query_pos: Vec3,
        max_distance: Option<f32>,
    ) -> Option<SlotClaimHandle> {
        if kind.seasonal_multiplier(self.season) <= 0.01 {
            return None;
        }
        let query = SmartObjectClaimQuery {
            agent_id,
            query_pos,
            required_tags: vec![kind.activity_tag().to_string()],
            user_tags: std::collections::BTreeSet::new(),
            max_distance,
            priority: ClaimPriority::Normal,
            reservation_ttl_ticks: None,
        };
        self.registry.find_and_claim_slot_filtered(&query)
    }

    /// Deplete nectar/fruit resource during an active visit, updating scent emission.
    pub fn harvest_resource(&mut self, object_id: SmartObjectId, amount: f32) -> f32 {
        let Some(meta) = self.flora_meta.get_mut(&object_id) else {
            return 0.0;
        };
        let taken = amount.max(0.0).min(meta.resource_level);
        meta.resource_level = (meta.resource_level - taken).clamp(0.0, 1.0);
        if meta.kind == FloraSmartObjectKind::NectarBloom {
            let mult = meta.kind.seasonal_multiplier(self.season);
            meta.scent_emission = (meta.resource_level * mult).clamp(0.0, 1.0);
        }
        taken
    }

    /// Step smart object reservation TTLs and replenish nectar/fruit slowly over time.
    pub fn step_tick(&mut self, dt_secs: f32) {
        self.registry.step_tick();
        let regen = 0.025 * dt_secs.max(0.0);
        let season = self.season;
        for meta in self.flora_meta.values_mut() {
            let mult = meta.kind.seasonal_multiplier(season);
            if mult > 0.01 {
                meta.resource_level = (meta.resource_level + regen * mult).clamp(0.0, 1.0);
            }
            if meta.kind == FloraSmartObjectKind::NectarBloom {
                meta.scent_emission = (meta.resource_level * mult).clamp(0.0, 1.0);
            }
        }
    }
}

// ============================================================================
// 2. ZoneGraphTopology Climbable Bough & Fallen-Bridge Lanes
// ============================================================================

/// Tag applied to climbable botanical bough lanes in [`ZoneGraphTopology`].
pub const TAG_CLIMBABLE_BOUGH: &str = "climbable_bough";
/// Tag applied to fallen-log river-crossing bridge lanes in [`ZoneGraphTopology`].
pub const TAG_FALLEN_BRIDGE: &str = "fallen_bridge";
/// Tag applied to elevated canopy wildlife highway lanes.
pub const TAG_CANOPY_HIGHWAY: &str = "canopy_highway";

/// Helper constructing climbable bough and fallen-bridge lanes inside [`ZoneGraphTopology`].
#[derive(Clone, Debug, Default)]
pub struct ArborZoneGraphBuilder {
    next_lane_id: u32,
}

impl ArborZoneGraphBuilder {
    #[must_use]
    pub const fn new(start_lane_id: u32) -> Self {
        Self {
            next_lane_id: if start_lane_id == 0 { 1 } else { start_lane_id },
        }
    }

    fn alloc_id(&mut self) -> LaneId {
        let id = LaneId(self.next_lane_id);
        self.next_lane_id = self.next_lane_id.saturating_add(1);
        id
    }

    /// Add a climbable bough polyline lane (e.g. for squirrels, arboreal NPCs, or perching birds).
    pub fn add_climbable_bough_lane(
        &mut self,
        graph: &mut ZoneGraphTopology,
        zone_id: u32,
        points: Vec<Vec3>,
        bough_radius_m: f32,
        traversal_speed_mps: f32,
    ) -> LaneId {
        let id = self.alloc_id();
        let lane = ZoneLane::new(
            id,
            zone_id,
            points,
            (bough_radius_m * 2.0).max(0.25),
            traversal_speed_mps.max(0.5),
        )
        .with_direction(LaneDirection::Forward)
        .with_tag(TAG_CLIMBABLE_BOUGH)
        .with_tag(TAG_CANOPY_HIGHWAY);
        graph.add_lane(lane)
    }

    /// Add a fallen-log bridge lane spanning a river bank-to-bank (bidirectional forward/backward).
    pub fn add_fallen_bridge_lane(
        &mut self,
        graph: &mut ZoneGraphTopology,
        zone_id: u32,
        bank_a: Vec3,
        bank_b: Vec3,
        log_radius_m: f32,
        traversal_speed_mps: f32,
    ) -> (LaneId, LaneId) {
        let width = (log_radius_m * 2.0).max(0.35);
        let speed = traversal_speed_mps.max(0.5);
        let mid = 0.5 * (bank_a + bank_b) + Vec3::Y * (log_radius_m * 0.15);

        let fwd_id = self.alloc_id();
        let fwd = ZoneLane::new(fwd_id, zone_id, vec![bank_a, mid, bank_b], width, speed)
            .with_direction(LaneDirection::Forward)
            .with_tag(TAG_FALLEN_BRIDGE)
            .with_tag(TAG_CLIMBABLE_BOUGH);
        graph.add_lane(fwd);

        let rev_id = self.alloc_id();
        let rev = ZoneLane::new(rev_id, zone_id, vec![bank_b, mid, bank_a], width, speed)
            .with_direction(LaneDirection::Forward)
            .with_tag(TAG_FALLEN_BRIDGE)
            .with_tag(TAG_CLIMBABLE_BOUGH);
        graph.add_lane(rev);

        let _ = graph.connect_adjacent_lanes(fwd_id, rev_id, true);
        (fwd_id, rev_id)
    }

    /// Connect two bough/bridge lanes seamlessly at a fork or riverbank junction.
    pub fn connect_bough_junction(
        &mut self,
        graph: &mut ZoneGraphTopology,
        from_lane: LaneId,
        to_lane: LaneId,
        bidirectional: bool,
    ) -> bool {
        if bidirectional {
            let ok_a = graph.connect_lanes(from_lane, to_lane, LaneLinkKind::Outgoing, false);
            let ok_b = graph.connect_lanes(to_lane, from_lane, LaneLinkKind::Outgoing, false);
            ok_a && ok_b
        } else {
            graph.connect_lanes(from_lane, to_lane, LaneLinkKind::Outgoing, false)
        }
    }
}

// ============================================================================
// 3. Pollinator Anemotaxis State Machine + Flock / SkyFlock Sync
// ============================================================================

/// Pollinator & micro-fauna anemotaxis state machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PollinatorAnemotaxisState {
    /// Free-flight wandering & Reynolds schooling while scanning for floral plumes.
    #[default]
    Cruise,
    /// Crosswind casting sweep perpendicular to wind vector to re-acquire a lost scent filament.
    CastPlume,
    /// Upwind surge + sinusoidal zigzag tracking a detected scent filament toward its bloom.
    UpwindZigzag,
    /// Landed on a claimed `NectarBloom` / `CanopyPerch` slot harvesting nectar.
    NectarLand,
    /// Startled burst flush upward & away from an acoustic disturbance (gunshot, axe, footsteps).
    AcousticFlush,
}

/// Pollinator / micro-fauna ecological guild.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PollinatorSpecies {
    HoneyBee,
    Bumblebee,
    Butterfly,
    Firefly,
    Hummingbird,
    Songbird,
}

/// Environmental wind, volatile floral scent filament, and acoustic disturbance sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ScentWindSample {
    #[serde(with = "serde_math::vec3")]
    pub wind_velocity: Vec3,
    /// Local volatile floral scent concentration in `[0.0, 1.0+]`.
    pub scent_concentration: f32,
    /// Spatial gradient of scent concentration pointing toward richer filament core.
    #[serde(with = "serde_math::vec3")]
    pub scent_gradient: Vec3,
    /// Nearest visible bloom position when within visual/close range.
    #[serde(with = "serde_math::option_vec3")]
    pub visible_bloom_pos: Option<Vec3>,
    /// Optional acoustic disturbance `(origin, impulse_strength)`.
    pub acoustic_impulse: Option<([f32; 3], f32)>,
}

/// Individual pollinator agent simulated deterministically by [`PollinatorEcologySystem`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PollinatorAgent {
    pub id: EntityId,
    pub species: PollinatorSpecies,
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub velocity: Vec3,
    pub state: PollinatorAnemotaxisState,
    pub state_timer_s: f32,
    pub phase_rad: f32,
    pub nectar_carried: f32,
    pub claimed_slot: Option<SlotClaimHandle>,
    #[serde(with = "serde_math::vec3")]
    pub flush_velocity: Vec3,
}

impl PollinatorAgent {
    #[must_use]
    pub fn new(id: EntityId, species: PollinatorSpecies, position: Vec3, velocity: Vec3) -> Self {
        Self {
            id,
            species,
            position,
            velocity,
            state: PollinatorAnemotaxisState::Cruise,
            state_timer_s: 0.0,
            phase_rad: ((id.0 % 628) as f32) * 0.01,
            nectar_carried: 0.0,
            claimed_slot: None,
            flush_velocity: Vec3::ZERO,
        }
    }
}

/// Acoustic flush impulse snapshot ready to forward to `SkyFlockSystem::apply_gunshot_impulse`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkyFlockFlushImpulse {
    #[serde(with = "serde_math::vec3")]
    pub origin: Vec3,
    pub radius_m: f32,
    pub impulse_strength: f32,
}

/// Tuning parameters for [`PollinatorEcologySystem`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PollinatorEcologyConfig {
    pub scent_detect_threshold: f32,
    pub scent_loss_threshold: f32,
    pub bloom_visual_land_radius_m: f32,
    pub acoustic_flush_threshold: f32,
    pub acoustic_flush_radius_m: f32,
    pub flush_duration_s: f32,
    pub cast_timeout_s: f32,
    pub nectar_feed_duration_s: f32,
    pub cruise_speed_mps: f32,
    pub surge_speed_mps: f32,
}

impl Default for PollinatorEcologyConfig {
    fn default() -> Self {
        Self {
            scent_detect_threshold: 0.12,
            scent_loss_threshold: 0.04,
            bloom_visual_land_radius_m: 1.6,
            acoustic_flush_threshold: 0.45,
            acoustic_flush_radius_m: 18.0,
            flush_duration_s: 2.2,
            cast_timeout_s: 3.0,
            nectar_feed_duration_s: 2.5,
            cruise_speed_mps: 3.2,
            surge_speed_mps: 4.5,
        }
    }
}

/// Deterministic pollinator anemotaxis + SmartObject foraging + Flock/SkyFlock coordinator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PollinatorEcologySystem {
    pub config: PollinatorEcologyConfig,
    pub agents: Vec<PollinatorAgent>,
    pub pending_sky_flushes: Vec<SkyFlockFlushImpulse>,
    pub elapsed_s: f32,
}

impl Default for PollinatorEcologySystem {
    fn default() -> Self {
        Self::new(PollinatorEcologyConfig::default())
    }
}

impl PollinatorEcologySystem {
    #[must_use]
    pub fn new(config: PollinatorEcologyConfig) -> Self {
        Self {
            config,
            agents: Vec::new(),
            pending_sky_flushes: Vec::new(),
            elapsed_s: 0.0,
        }
    }

    pub fn spawn_agent(&mut self, agent: PollinatorAgent) {
        self.agents.push(agent);
    }

    /// Trigger an acoustic disturbance impulse across nearby pollinators and queue a
    /// [`SkyFlockFlushImpulse`] for `SkyFlockSystem::apply_gunshot_impulse` synchronization.
    pub fn trigger_acoustic_disturbance(
        &mut self,
        origin: Vec3,
        radius_m: f32,
        impulse_strength: f32,
        flora: &mut FloraSmartObjectRegistry,
    ) -> usize {
        let r = radius_m.max(0.5);
        let strength = impulse_strength.max(0.0);
        if strength >= self.config.acoustic_flush_threshold {
            self.pending_sky_flushes.push(SkyFlockFlushImpulse {
                origin,
                radius_m: r,
                impulse_strength: strength * 6.0,
            });
        }
        let mut flushed = 0usize;
        for agent in &mut self.agents {
            let delta = agent.position - origin;
            let dist = delta.length();
            if dist <= r && strength >= self.config.acoustic_flush_threshold {
                if let Some(claim) = agent.claimed_slot.take() {
                    let _ = flora.registry.release_slot(claim);
                }
                let dir = (delta + Vec3::Y * (0.75 * r.max(1.0))).normalize_or(Vec3::Y);
                agent.state = PollinatorAnemotaxisState::AcousticFlush;
                agent.state_timer_s = self.config.flush_duration_s;
                agent.flush_velocity = dir * (self.config.surge_speed_mps * (1.2 + strength));
                agent.velocity = agent.flush_velocity;
                flushed += 1;
            }
        }
        flushed
    }

    /// Step all pollinators with a per-agent [`ScentWindSample`] closure, updating
    /// anemotaxis state transitions, `FloraSmartObjectRegistry` claims, and positions.
    pub fn step<F>(&mut self, dt: f32, flora: &mut FloraSmartObjectRegistry, mut sample_env: F)
    where
        F: FnMut(&PollinatorAgent) -> ScentWindSample,
    {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }
        self.elapsed_s += dt;
        flora.step_tick(dt);

        let winter_dormant =
            FloraSmartObjectKind::NectarBloom.seasonal_multiplier(flora.season) <= 0.01;

        for agent in &mut self.agents {
            agent.phase_rad = (agent.phase_rad + dt * 5.2) % std::f32::consts::TAU;
            let env = sample_env(agent);

            // Check immediate local acoustic disturbance from sample.
            if let Some((imp_origin_arr, imp_strength)) = env.acoustic_impulse {
                let imp_origin = Vec3::from_array(imp_origin_arr);
                if imp_strength >= self.config.acoustic_flush_threshold
                    && agent.position.distance(imp_origin) <= self.config.acoustic_flush_radius_m
                    && agent.state != PollinatorAnemotaxisState::AcousticFlush
                {
                    if let Some(claim) = agent.claimed_slot.take() {
                        let _ = flora.registry.release_slot(claim);
                    }
                    let away = (agent.position - imp_origin + Vec3::Y * 3.0).normalize_or(Vec3::Y);
                    agent.state = PollinatorAnemotaxisState::AcousticFlush;
                    agent.state_timer_s = self.config.flush_duration_s;
                    agent.flush_velocity = away * (self.config.surge_speed_mps * 1.6);
                    self.pending_sky_flushes.push(SkyFlockFlushImpulse {
                        origin: imp_origin,
                        radius_m: self.config.acoustic_flush_radius_m,
                        impulse_strength: imp_strength * 6.0,
                    });
                }
            }

            let wind_horiz = Vec3::new(env.wind_velocity.x, 0.0, env.wind_velocity.z);
            let wind_dir = wind_horiz.normalize_or(Vec3::X);
            let upwind_dir = -wind_dir;
            let crosswind_dir = Vec3::new(-wind_dir.z, 0.0, wind_dir.x);

            match agent.state {
                PollinatorAnemotaxisState::Cruise => {
                    if !winter_dormant
                        && env.scent_concentration >= self.config.scent_detect_threshold
                    {
                        agent.state = PollinatorAnemotaxisState::UpwindZigzag;
                        agent.state_timer_s = 0.0;
                    } else {
                        let wander = Vec3::new(
                            (agent.phase_rad * 0.7).cos(),
                            0.25 * (agent.phase_rad * 1.3).sin(),
                            (agent.phase_rad * 0.7).sin(),
                        )
                        .normalize_or(Vec3::X);
                        let desired = (wander * 0.7 + env.wind_velocity * 0.15)
                            .normalize_or(Vec3::X)
                            * self.config.cruise_speed_mps;
                        agent.velocity = agent.velocity.lerp(desired, (dt * 3.0).clamp(0.0, 1.0));
                        agent.position += agent.velocity * dt;
                    }
                }
                PollinatorAnemotaxisState::CastPlume => {
                    agent.state_timer_s += dt;
                    if !winter_dormant
                        && env.scent_concentration >= self.config.scent_detect_threshold
                    {
                        agent.state = PollinatorAnemotaxisState::UpwindZigzag;
                        agent.state_timer_s = 0.0;
                    } else if agent.state_timer_s >= self.config.cast_timeout_s {
                        agent.state = PollinatorAnemotaxisState::Cruise;
                        agent.state_timer_s = 0.0;
                    } else {
                        // Wide crosswind casting sweeps to re-intersect the odour filament.
                        let sweep = crosswind_dir * agent.phase_rad.sin();
                        let desired = (sweep + upwind_dir * 0.15).normalize_or(crosswind_dir)
                            * self.config.cruise_speed_mps;
                        agent.velocity = agent.velocity.lerp(desired, (dt * 4.0).clamp(0.0, 1.0));
                        agent.position += agent.velocity * dt;
                    }
                }
                PollinatorAnemotaxisState::UpwindZigzag => {
                    if winter_dormant || env.scent_concentration < self.config.scent_loss_threshold
                    {
                        agent.state = PollinatorAnemotaxisState::CastPlume;
                        agent.state_timer_s = 0.0;
                    } else if let Some(bloom_pos) = env.visible_bloom_pos
                        && agent.position.distance(bloom_pos)
                            <= self.config.bloom_visual_land_radius_m
                        && let Some(claim) = flora.claim_flora_slot(
                            agent.id,
                            FloraSmartObjectKind::NectarBloom,
                            agent.position,
                            Some(self.config.bloom_visual_land_radius_m + 1.0),
                        )
                    {
                        let _ = flora.registry.begin_use_slot(claim);
                        agent.claimed_slot = Some(claim);
                        agent.position = bloom_pos;
                        agent.velocity = Vec3::ZERO;
                        agent.state = PollinatorAnemotaxisState::NectarLand;
                        agent.state_timer_s = 0.0;
                    } else {
                        // Surge upwind + track positive scent gradient with sinusoidal zigzag.
                        let zigzag = crosswind_dir * (0.55 * agent.phase_rad.sin());
                        let grad_steer = env.scent_gradient.normalize_or_zero() * 0.65;
                        let target_dir = if let Some(bp) = env.visible_bloom_pos {
                            (bp - agent.position).normalize_or(upwind_dir)
                        } else {
                            (upwind_dir + zigzag + grad_steer).normalize_or(upwind_dir)
                        };
                        let desired = target_dir * self.config.surge_speed_mps;
                        agent.velocity = agent.velocity.lerp(desired, (dt * 5.0).clamp(0.0, 1.0));
                        agent.position += agent.velocity * dt;
                    }
                }
                PollinatorAnemotaxisState::NectarLand => {
                    agent.state_timer_s += dt;
                    if let Some(claim) = agent.claimed_slot {
                        let harvested = flora.harvest_resource(claim.object_id, 0.25 * dt);
                        agent.nectar_carried = (agent.nectar_carried + harvested).min(1.0);
                    }
                    if agent.state_timer_s >= self.config.nectar_feed_duration_s {
                        if let Some(claim) = agent.claimed_slot.take() {
                            let _ = flora.registry.release_slot(claim);
                        }
                        agent.state = PollinatorAnemotaxisState::Cruise;
                        agent.state_timer_s = 0.0;
                        agent.velocity = Vec3::Y * 1.2 + wind_dir * 0.8;
                    }
                }
                PollinatorAnemotaxisState::AcousticFlush => {
                    agent.state_timer_s -= dt;
                    agent.velocity = agent
                        .velocity
                        .lerp(agent.flush_velocity, (dt * 6.0).clamp(0.0, 1.0));
                    agent.position += agent.velocity * dt;
                    if agent.state_timer_s <= 0.0 {
                        agent.state = PollinatorAnemotaxisState::Cruise;
                        agent.state_timer_s = 0.0;
                    }
                }
            }
        }
    }

    /// Synchronize pollinator positions/velocities & active acoustic flush threats into a
    /// [`FlockSimulation`] school and step Reynolds boids seamlessly.
    pub fn sync_with_flock_simulation(
        &mut self,
        flock: &mut FlockSimulation,
        obstacles: &[crate::flock::FlockObstacle],
    ) {
        let threats: Vec<FlockThreat> = self
            .pending_sky_flushes
            .iter()
            .map(|f| FlockThreat {
                position: f.origin,
                awareness_radius: f.radius_m,
            })
            .collect();

        // Update matching FlockMember records or sync positions back.
        for (agent, member) in self.agents.iter_mut().zip(flock.members.iter_mut()) {
            if agent.state == PollinatorAnemotaxisState::Cruise {
                // In Cruise mode, Reynolds flock cohesion/alignment guides the pollinator.
                agent.position = member.position;
                agent.velocity = member.velocity;
            } else {
                // During active plume tracking / landing / flush, anemotaxis overrides boid position.
                member.position = agent.position;
                member.velocity = agent.velocity;
            }
        }

        flock.step(&threats, obstacles);

        for (agent, member) in self.agents.iter_mut().zip(flock.members.iter_mut()) {
            if agent.state == PollinatorAnemotaxisState::Cruise {
                agent.position = member.position;
                agent.velocity = member.velocity;
            } else {
                member.position = agent.position;
                member.velocity = agent.velocity;
            }
        }
    }

    /// Drain queued [`SkyFlockFlushImpulse`] events so callers can call
    /// `SkyFlockSystem::apply_gunshot_impulse(imp.origin, imp.radius_m, imp.impulse_strength)`.
    pub fn drain_sky_flock_flushes(&mut self) -> Vec<SkyFlockFlushImpulse> {
        std::mem::take(&mut self.pending_sky_flushes)
    }
}

// ============================================================================
// 4. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flock::FlockConfig;

    #[test]
    fn flora_smart_objects_respect_seasonal_multipliers_and_arbor_zone_graph_routes() {
        let mut flora = FloraSmartObjectRegistry::new(EcologySeason::Spring);
        let bloom_id = flora.spawn_flora(
            FloraSmartObjectKind::NectarBloom,
            Vec3::new(4.0, 2.0, 0.0),
            Quat::IDENTITY,
            1.0,
        );
        let den_id = flora.spawn_flora(
            FloraSmartObjectKind::HollowDen,
            Vec3::new(0.0, 3.0, 0.0),
            Quat::IDENTITY,
            1.0,
        );

        assert!(
            FloraSmartObjectKind::NectarBloom.seasonal_multiplier(EcologySeason::Spring)
                > FloraSmartObjectKind::NectarBloom.seasonal_multiplier(EcologySeason::Autumn)
        );
        assert!(
            FloraSmartObjectKind::HollowDen.seasonal_multiplier(EcologySeason::Winter)
                > FloraSmartObjectKind::HollowDen.seasonal_multiplier(EcologySeason::Summer)
        );

        // Claimable in Spring.
        let claim = flora
            .claim_flora_slot(
                EntityId(7),
                FloraSmartObjectKind::NectarBloom,
                Vec3::ZERO,
                Some(20.0),
            )
            .expect("spring bloom claimable");
        assert_eq!(claim.object_id, bloom_id);
        assert!(flora.registry.release_slot(claim));

        // Transition to Winter: NectarBloom becomes dormant and unclaimable, HollowDen boosts.
        flora.set_season(EcologySeason::Winter);
        assert!(
            flora
                .claim_flora_slot(
                    EntityId(7),
                    FloraSmartObjectKind::NectarBloom,
                    Vec3::ZERO,
                    None
                )
                .is_none()
        );
        let den_claim = flora
            .claim_flora_slot(
                EntityId(7),
                FloraSmartObjectKind::HollowDen,
                Vec3::ZERO,
                None,
            )
            .expect("winter den claimable");
        assert_eq!(den_claim.object_id, den_id);

        // ZoneGraphTopology climbable bough + fallen-bridge lane routing.
        let mut zg = ZoneGraphTopology::new();
        let mut builder = ArborZoneGraphBuilder::new(1);
        let bough_a = builder.add_climbable_bough_lane(
            &mut zg,
            1,
            vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(4.0, 2.0, 0.0)],
            0.25,
            3.0,
        );
        let (bridge_fwd, _bridge_rev) = builder.add_fallen_bridge_lane(
            &mut zg,
            1,
            Vec3::new(4.0, 2.0, 0.0),
            Vec3::new(12.0, 2.0, 0.0),
            0.40,
            2.5,
        );
        let bough_b = builder.add_climbable_bough_lane(
            &mut zg,
            1,
            vec![Vec3::new(12.0, 2.0, 0.0), Vec3::new(16.0, 4.0, 0.0)],
            0.22,
            3.0,
        );
        assert!(builder.connect_bough_junction(&mut zg, bough_a, bridge_fwd, false));
        assert!(builder.connect_bough_junction(&mut zg, bridge_fwd, bough_b, false));

        let route = zg
            .route_lanes(bough_a, bough_b, &[TAG_CLIMBABLE_BOUGH], true)
            .expect("arboreal bough + fallen bridge route must succeed");
        assert_eq!(route.lanes, vec![bough_a, bridge_fwd, bough_b]);
    }

    #[test]
    fn pollinator_anemotaxis_state_machine_and_flock_acoustic_flush() {
        let mut flora = FloraSmartObjectRegistry::new(EcologySeason::Spring);
        let bloom_pos = Vec3::new(0.0, 2.0, 0.0);
        let _bloom = flora.spawn_flora(
            FloraSmartObjectKind::NectarBloom,
            bloom_pos,
            Quat::IDENTITY,
            1.0,
        );

        let mut sys = PollinatorEcologySystem::new(PollinatorEcologyConfig::default());
        // Spawn bee downwind (+X) from the bloom; wind blows along +X.
        sys.spawn_agent(PollinatorAgent::new(
            EntityId(1),
            PollinatorSpecies::HoneyBee,
            Vec3::new(5.0, 2.0, 0.0),
            Vec3::ZERO,
        ));

        // 1. Cruise -> UpwindZigzag upon encountering scent filament.
        sys.step(0.05, &mut flora, |_| ScentWindSample {
            wind_velocity: Vec3::new(3.0, 0.0, 0.0),
            scent_concentration: 0.45,
            scent_gradient: Vec3::new(-1.0, 0.0, 0.0),
            visible_bloom_pos: Some(bloom_pos),
            acoustic_impulse: None,
        });
        assert_eq!(sys.agents[0].state, PollinatorAnemotaxisState::UpwindZigzag);

        // 2. Plume loss -> CastPlume.
        sys.step(0.05, &mut flora, |_| ScentWindSample {
            wind_velocity: Vec3::new(3.0, 0.0, 0.0),
            scent_concentration: 0.01,
            scent_gradient: Vec3::ZERO,
            visible_bloom_pos: None,
            acoustic_impulse: None,
        });
        assert_eq!(sys.agents[0].state, PollinatorAnemotaxisState::CastPlume);

        // 3. Re-acquire plume and surge upwind until NectarLand on the bloom.
        for _ in 0..80 {
            sys.step(0.05, &mut flora, |_| ScentWindSample {
                wind_velocity: Vec3::new(3.0, 0.0, 0.0),
                scent_concentration: 0.75,
                scent_gradient: Vec3::new(-1.0, 0.0, 0.0),
                visible_bloom_pos: Some(bloom_pos),
                acoustic_impulse: None,
            });
            if sys.agents[0].state == PollinatorAnemotaxisState::NectarLand {
                break;
            }
        }
        assert_eq!(sys.agents[0].state, PollinatorAnemotaxisState::NectarLand);
        assert!(sys.agents[0].claimed_slot.is_some());

        // 4. Step feeding slightly so nectar is harvested, then trigger AcousticFlush.
        sys.step(0.2, &mut flora, |_| ScentWindSample::default());
        assert!(sys.agents[0].nectar_carried > 0.0);

        let flushed =
            sys.trigger_acoustic_disturbance(Vec3::new(1.0, 1.0, 0.0), 12.0, 1.5, &mut flora);
        assert_eq!(flushed, 1);
        assert_eq!(
            sys.agents[0].state,
            PollinatorAnemotaxisState::AcousticFlush
        );
        assert!(
            sys.agents[0].claimed_slot.is_none(),
            "flush must release claimed bloom slot"
        );

        let sky_impulses = sys.drain_sky_flock_flushes();
        assert_eq!(sky_impulses.len(), 1);

        // 5. Sync with FlockSimulation.
        let mut flock = FlockSimulation::new(FlockConfig::default(), None, 7);
        flock.spawn_in_sphere(1, Vec3::new(0.0, 2.0, 0.0), 1.0);
        sys.sync_with_flock_simulation(&mut flock, &[]);
        assert_eq!(flock.members[0].position, sys.agents[0].position);
    }
}
