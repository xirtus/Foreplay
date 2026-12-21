// SPDX-License-Identifier: MPL-2.0
//! Live `.fscn` SceneTree -> Universal Subsystem Hydration & 120 Hz Playable Session Runner.
//!
//! Automatically hydrates Wave 2–13 runtime subsystems from [`IrScene`] nodes, properties,
//! and `[feel_spec]` overrides, stepping every hydrated system deterministically at `120 Hz`
//! (`dt = 1.0 / 120.0`).

use crate::polyamour_runtime::pack_node_id;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_abilities::duel::{AtbGauge, BossPart, CombatStance, DuelState, PostureState};
use foreplay_abilities::{
    AbilityFrameData, AbilitySystemComponent, AttributeSet, GameplayAbilitySpec, GameplayTag,
    GameplayTagContainer,
};
use foreplay_core::camera_rig::{CameraRig, CameraRigConfig, LockOnTarget};
use foreplay_core::world_director::{
    DirectedActor, DirectedActorId, DirectorObserver, DirectorTier, TierHysteresisBand,
    WorldDirector, WorldDirectorConfig,
};
mod crossing;
mod encounter;
mod locomotion;
mod ravine;
mod temple;
pub use crossing::{HarborCorridor, TrafficCrossing};
pub use locomotion::{Locomotion, Mannequin};
pub use ravine::Ravine;
pub use temple::TempleWalk;

use foreplay_ir::{FscnParseError, IrNode, IrScene, IrValue, NodeId};
use foreplay_physics::PhysicsWorldState;
use foreplay_physics::skate::{
    GrindSpline, SkateInput, SkateTuning, SkateWorld, Stance, SurfaceMaterial,
};
use foreplay_physics::spinner_drone_ecb::{
    KiteDroneController, KiteDroneFeelSpec, KiteDroneInput, SableSpinnerFeelSpec,
    SableSpinnerInput, SableSpinnerRig,
};
use foreplay_render::{
    CelestialClock, CelestialFeelSpec, NoirAtmosphereConfig, NoirDetailKind, NoirDetailRangeCuller,
    NoirFeelSpec, NoirQualityTier, NoirSearchlight, OceanWaveField, SkyAtmosphereConfig,
    WaterFeelSpec, eval_noir_height_fog, eval_searchlight_rain_beam, eval_wet_puddle_ripple,
    evaluate_sky_palette,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Canonical fixed simulation rate (`120 Hz`).
pub const FIXED_STEP_HZ: f32 = 120.0;

/// Canonical fixed simulation timestep (`1.0 / 120.0` seconds).
pub const FIXED_DT_120HZ: f32 = 1.0 / FIXED_STEP_HZ;

/// Errors returned during `.fscn` scene parsing or subsystem hydration.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HydrationError {
    /// Failed to parse `.fscn` document text.
    #[error("failed to parse .fscn scene: {0}")]
    Parse(#[from] FscnParseError),
    /// Failed to read `.fscn` file from disk.
    #[error("failed to read .fscn scene file: {0}")]
    Io(String),
    #[error("invalid harbor corridor: {0}")]
    Corridor(String),
}

/// Per-entity hydrated GAS ability system and duel combat state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HydratedCombatant {
    pub node_id: NodeId,
    pub name: String,
    pub position: [f32; 3],
    pub abilities: AbilitySystemComponent,
    pub duel: DuelState,
}

/// Deterministic telemetry receipt emitted after stepping a [`HydratedGameSession`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionTelemetryReceipt {
    pub scene_name: String,
    pub frame_count: u64,
    pub dt_seconds: f32,
    pub active_subsystems: Vec<String>,
    pub camera_pos: [f32; 3],
    pub water_height_at_origin: Option<f32>,
    pub sky_daylight_factor: Option<f32>,
    pub state_hash_u64: u64,
}

/// Live, deterministically steppable multi-subsystem runtime hydrated from an [`IrScene`].
#[derive(Debug, Clone)]
pub struct HydratedGameSession {
    pub scene: IrScene,
    pub frame_count: u64,
    pub skate_world: Option<SkateWorld>,
    pub sable_spinner: Option<SableSpinnerRig>,
    pub kite_drone: Option<KiteDroneController>,
    pub ocean_wave_field: Option<OceanWaveField>,
    pub water_feel_spec: Option<WaterFeelSpec>,
    pub water_time_s: f32,
    pub noir_atmosphere: Option<NoirAtmosphereConfig>,
    pub noir_culler: Option<NoirDetailRangeCuller>,
    pub noir_feel_spec: Option<NoirFeelSpec>,
    pub noir_searchlight: Option<NoirSearchlight>,
    pub noir_time_s: f32,
    pub celestial_clock: Option<CelestialClock>,
    pub sky_atmosphere: Option<SkyAtmosphereConfig>,
    pub celestial_feel_spec: Option<CelestialFeelSpec>,
    pub world_director: Option<WorldDirector>,
    pub crossing: Option<TrafficCrossing>,
    pub corridor: Option<HarborCorridor>,
    pub locomotion: Option<Locomotion>,
    pub ravine: Option<Ravine>,
    pub temple_walk: Option<TempleWalk>,
    pub combatants: BTreeMap<NodeId, HydratedCombatant>,
    pub camera_rig: Option<CameraRig>,
    pub physics_world: PhysicsWorldState,
    focal_position: Vec3,
    focal_velocity: Vec3,
    lock_on_targets: Vec<LockOnTarget>,
    noir_tracked_entities: Vec<(u64, NoirDetailKind, Vec3)>,
    last_water_height_at_origin: Option<f32>,
    last_sky_daylight_factor: Option<f32>,
}

impl HydratedGameSession {
    /// Parses `.fscn` text into an [`IrScene`] and automatically hydrates all matching runtime subsystems.
    pub fn from_fscn_str(fscn: &str) -> Result<Self, HydrationError> {
        let scene = IrScene::from_fscn_str(fscn)?;
        Self::try_from_ir_scene(scene)
    }

    /// Reads a `.fscn` file from `path` and hydrates a [`HydratedGameSession`].
    pub fn from_fscn_path(path: impl AsRef<Path>) -> Result<Self, HydrationError> {
        let path_ref = path.as_ref();
        let content = std::fs::read_to_string(path_ref)
            .map_err(|e| HydrationError::Io(format!("{}: {e}", path_ref.display())))?;
        Self::from_fscn_str(&content)
    }

    /// Fallible path for user-authored scene data.
    pub fn try_from_ir_scene(scene: IrScene) -> Result<Self, HydrationError> {
        let corridor = HarborCorridor::matches(&scene)
            .then(|| HarborCorridor::from_scene(&scene))
            .transpose()
            .map_err(HydrationError::Corridor)?;
        Ok(Self::hydrate_scene(scene, corridor))
    }

    /// Compatibility path for existing IR. A malformed optional controller
    /// leaves its subsystem inactive. Importers should use try_from_ir_scene.
    #[must_use]
    pub fn from_ir_scene(scene: IrScene) -> Self {
        let corridor = if HarborCorridor::matches(&scene) {
            HarborCorridor::from_scene(&scene).ok()
        } else {
            None
        };
        Self::hydrate_scene(scene, corridor)
    }

    fn hydrate_scene(scene: IrScene, corridor: Option<HarborCorridor>) -> Self {
        let physics_world = hydrate_physics_world(&scene);
        let skate_world = hydrate_skate_world(&scene);
        let (sable_spinner, kite_drone) = hydrate_sable_and_kite(&scene);
        let (ocean_wave_field, water_feel_spec) = match hydrate_water(&scene) {
            Some((ocean, spec)) => (Some(ocean), Some(spec)),
            None => (None, None),
        };
        let (noir_atmosphere, noir_culler, noir_feel_spec, noir_searchlight, noir_tracked_entities) =
            match hydrate_noir(&scene) {
                Some((cfg, culler, spec, light, tracked)) => {
                    (Some(cfg), Some(culler), Some(spec), Some(light), tracked)
                }
                None => (None, None, None, None, Vec::new()),
            };
        let (celestial_clock, sky_atmosphere, celestial_feel_spec) = match hydrate_celestial(&scene)
        {
            Some((clock, sky, spec)) => (Some(clock), Some(sky), Some(spec)),
            None => (None, None, None),
        };
        let locomotion = Locomotion::hydrate(&scene);
        let ravine = Ravine::hydrate(&scene);
        let temple_walk = TempleWalk::hydrate(&scene);
        let crossing = TrafficCrossing::hydrate(&scene);
        let world_director = hydrate_world_director(&scene);
        let combatants = hydrate_combatants(&scene);

        let initial_focal = determine_initial_focal_position(
            &scene,
            skate_world.as_ref(),
            sable_spinner.as_ref(),
            &combatants,
        );
        let (camera_rig, lock_on_targets) =
            match hydrate_camera_rig(&scene, initial_focal, &physics_world) {
                Some((rig, targets)) => (Some(rig), targets),
                None => (None, Vec::new()),
            };

        let last_water_height_at_origin = ocean_wave_field
            .as_ref()
            .map(|ocean| ocean.sample_surface(0.0, 0.0, 0.0).height);
        let last_sky_daylight_factor = celestial_clock
            .as_ref()
            .map(|clock| clock.ephemeris().daylight_factor);

        Self {
            scene,
            frame_count: 0,
            skate_world,
            sable_spinner,
            kite_drone,
            ocean_wave_field,
            water_feel_spec,
            water_time_s: 0.0,
            noir_atmosphere,
            noir_culler,
            noir_feel_spec,
            noir_searchlight,
            noir_time_s: 0.0,
            celestial_clock,
            sky_atmosphere,
            celestial_feel_spec,
            locomotion,
            ravine,
            temple_walk,
            crossing,
            corridor,
            world_director,
            combatants,
            camera_rig,
            physics_world,
            focal_position: initial_focal,
            focal_velocity: Vec3::ZERO,
            lock_on_targets,
            noir_tracked_entities,
            last_water_height_at_origin,
            last_sky_daylight_factor,
        }
    }

    /// Advances every hydrated subsystem deterministically by one `120 Hz` tick (`1.0 / 120.0` s).
    pub fn step_120hz(&mut self) {
        let dt = FIXED_DT_120HZ;
        self.frame_count = self.frame_count.saturating_add(1);

        if let Some(rig) = &mut self.locomotion {
            rig.step(self.frame_count);
        }
        if let Some(ravine) = &mut self.ravine {
            ravine.step(self.frame_count);
        }
        if let Some(walk) = &mut self.temple_walk {
            self.focal_velocity = walk.step(&self.physics_world, self.frame_count);
            self.focal_position = walk.position;
            if let Some(hero) = self.combatants.get_mut(&walk.hero) {
                hero.position = walk.position.to_array();
            }
        }

        if let Some(crossing) = &mut self.crossing {
            crossing.step();
        }
        if let Some(corridor) = &mut self.corridor {
            corridor.step();
        }

        if let Some(skate) = &mut self.skate_world {
            let _events = skate.step_fixed(SkateInput::default());
            if self.sable_spinner.is_none() {
                self.focal_position = skate.board.position;
                self.focal_velocity = skate.board.velocity;
            }
        }

        if let Some(spinner) = &mut self.sable_spinner {
            let _telem = spinner.step(dt, SableSpinnerInput::default(), &self.physics_world);
            self.focal_position = spinner.position;
            self.focal_velocity = spinner.linear_velocity;
            if let Some(drone) = &mut self.kite_drone {
                let _drone_telem = drone.step(
                    dt,
                    KiteDroneInput::default(),
                    spinner.position,
                    spinner.rotation,
                    spinner.linear_velocity,
                );
            }
        } else if let Some(drone) = &mut self.kite_drone {
            let _drone_telem = drone.step(
                dt,
                KiteDroneInput::default(),
                self.focal_position,
                Quat::IDENTITY,
                self.focal_velocity,
            );
        }

        if let Some(rig) = &mut self.camera_rig {
            let physics = &self.physics_world;
            rig.update(
                self.focal_position,
                self.focal_velocity,
                0.0,
                0.0,
                &self.lock_on_targets,
                dt,
                |origin, dir, max_dist| {
                    physics
                        .ray_cast_3d(origin, origin + dir * max_dist, 1)
                        .map(|hit| hit.distance)
                },
            );
        }

        if let Some(director) = &mut self.world_director {
            let cam_forward = self
                .camera_rig
                .as_ref()
                .map_or(-Vec3::Z, |rig| rig.last_output().rotation * (-Vec3::Z));
            let observer = DirectorObserver::new(1, self.focal_position, cam_forward);
            let _report = director.step(&[observer], dt);
        }

        for combatant in self.combatants.values_mut() {
            combatant.abilities.step_tick();
            combatant.duel.step_tick();
        }

        if let (Some(clock), Some(sky)) = (&mut self.celestial_clock, &self.sky_atmosphere) {
            clock.advance_seconds(dt);
            let eph = clock.ephemeris();
            let _palette = evaluate_sky_palette(&eph, sky);
            self.last_sky_daylight_factor = Some(eph.daylight_factor);
        }

        if let Some(ocean) = &self.ocean_wave_field {
            self.water_time_s += dt;
            let sample = ocean.sample_surface(0.0, 0.0, self.water_time_s);
            self.last_water_height_at_origin = Some(sample.height);
        }

        if let (Some(noir_cfg), Some(culler)) = (&self.noir_atmosphere, &mut self.noir_culler) {
            self.noir_time_s += dt;
            let cam_pos = self
                .camera_rig
                .as_ref()
                .map_or(self.focal_position, |rig| rig.last_output().position);
            for &(id, kind, pos) in &self.noir_tracked_entities {
                let dist = cam_pos.distance(pos);
                let _decision = culler.update_tracked(id, kind, dist);
            }
            let _fog = eval_noir_height_fog(cam_pos, self.focal_position, noir_cfg);
            let _ripple = eval_wet_puddle_ripple(
                Vec2::new(self.focal_position.x, self.focal_position.z),
                self.noir_time_s,
                noir_cfg.rain_intensity,
                noir_cfg.wetness,
            );
            if let Some(light) = &self.noir_searchlight {
                let _beam = eval_searchlight_rain_beam(
                    self.focal_position,
                    cam_pos,
                    light,
                    noir_cfg,
                    self.noir_time_s,
                );
            }
        }
    }

    /// Executes `ticks` deterministic `120 Hz` simulation steps and returns a telemetry receipt.
    pub fn run_headless_ticks(&mut self, ticks: u32) -> SessionTelemetryReceipt {
        for _ in 0..ticks {
            self.step_120hz();
        }
        self.telemetry_receipt()
    }

    /// Returns a list of active hydrated subsystem names in deterministic canonical order.
    #[must_use]
    pub fn active_subsystem_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        if self.locomotion.is_some() {
            names.extend(["Locomotion", "OwnSkinRetargeter"].map(String::from));
        }
        if self.ravine.is_some() {
            names.extend(["Ravine", "BiomePcgGraph"].map(String::from));
        }
        if self.temple_walk.is_some() {
            names.extend(["TempleWalk", "ModalResonatorBank"].map(String::from));
        }
        if self.corridor.is_some() {
            names.extend(["HarborCorridor", "ZoneGraphTopology"].map(String::from));
        }
        if self.crossing.is_some() {
            names.extend(
                [
                    "TrafficIntersectionController",
                    "TrafficVehicleFollower",
                    "VatCrowdBatcher",
                ]
                .map(String::from),
            );
        }
        if self.skate_world.is_some() {
            names.push("SkateWorld".to_string());
        }
        if self.sable_spinner.is_some() {
            names.push("SableSpinnerRig".to_string());
        }
        if self.kite_drone.is_some() {
            names.push("KiteDroneController".to_string());
        }
        if self.ocean_wave_field.is_some() {
            names.push("OceanWaveField".to_string());
        }
        if self.water_feel_spec.is_some() {
            names.push("WaterFeelSpec".to_string());
        }
        if self.noir_atmosphere.is_some() {
            names.push("NoirAtmosphereConfig".to_string());
        }
        if self.noir_culler.is_some() {
            names.push("NoirDetailRangeCuller".to_string());
        }
        if self.celestial_clock.is_some() {
            names.push("CelestialClock".to_string());
        }
        if self.sky_atmosphere.is_some() {
            names.push("SkyAtmosphereConfig".to_string());
        }
        if self.world_director.is_some() {
            names.push("WorldDirector".to_string());
        }
        if !self.combatants.is_empty() {
            names.push("AbilitySystemComponent".to_string());
            names.push("DuelState".to_string());
        }
        if self.camera_rig.is_some() {
            names.push("CameraRig".to_string());
        }
        names
    }

    /// Captures the current [`SessionTelemetryReceipt`] and deterministic 64-bit state hash.
    #[must_use]
    pub fn telemetry_receipt(&self) -> SessionTelemetryReceipt {
        let camera_pos = self
            .camera_rig
            .as_ref()
            .map_or(self.focal_position.to_array(), |rig| {
                rig.last_output().position.to_array()
            });

        SessionTelemetryReceipt {
            scene_name: self.scene.name.clone(),
            frame_count: self.frame_count,
            dt_seconds: FIXED_DT_120HZ,
            active_subsystems: self.active_subsystem_names(),
            camera_pos,
            water_height_at_origin: self.last_water_height_at_origin,
            sky_daylight_factor: self.last_sky_daylight_factor,
            state_hash_u64: self.compute_state_hash(),
        }
    }

    /// Computes a deterministic FNV-1a 64-bit hash across all hydrated subsystem states.
    #[must_use]
    pub fn compute_state_hash(&self) -> u64 {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        fnv1a_u64(&mut h, self.frame_count);
        if let Some(rig) = &self.locomotion {
            rig.hash_into(&mut h);
        }
        if let Some(ravine) = &self.ravine {
            ravine.hash_into(&mut h);
        }
        if let Some(walk) = &self.temple_walk {
            walk.hash_into(&mut h);
        }
        if let Some(crossing) = &self.crossing {
            crossing.hash_into(&mut h);
        }
        if let Some(corridor) = &self.corridor {
            corridor.hash_into(&mut h);
        }

        if let Some(skate) = &self.skate_world {
            fnv1a_u64(&mut h, 1);
            fnv1a_u64(&mut h, skate.snapshot().state_hash());
        }

        if let Some(spinner) = &self.sable_spinner {
            fnv1a_u64(&mut h, 2);
            fnv1a_u64(&mut h, spinner.state_hash());
        }

        if let Some(drone) = &self.kite_drone {
            fnv1a_u64(&mut h, 3);
            fnv1a_u64(&mut h, drone.state_hash());
        }

        if let Some(ocean) = &self.ocean_wave_field {
            fnv1a_u64(&mut h, 4);
            fnv1a_f32(&mut h, self.water_time_s);
            fnv1a_f32(&mut h, ocean.wind_speed);
            fnv1a_f32(&mut h, ocean.swell_scale);
            fnv1a_f32(&mut h, ocean.choppiness);
            fnv1a_f32(&mut h, ocean.base_level);
            fnv1a_f32(&mut h, ocean.foam_threshold);
            if let Some(wh) = self.last_water_height_at_origin {
                fnv1a_f32(&mut h, wh);
            }
        }

        if let (Some(noir), Some(culler)) = (&self.noir_atmosphere, &self.noir_culler) {
            fnv1a_u64(&mut h, 5);
            fnv1a_f32(&mut h, self.noir_time_s);
            fnv1a_f32(&mut h, noir.fog_density);
            fnv1a_f32(&mut h, noir.rain_intensity);
            fnv1a_f32(&mut h, noir.wetness);
            fnv1a_f32(&mut h, culler.detail_range_multiplier);
            fnv1a_u64(&mut h, culler.tracked_count() as u64);
            let cam = self
                .camera_rig
                .as_ref()
                .map_or(self.focal_position, |r| r.last_output().position);
            let fog = eval_noir_height_fog(cam, self.focal_position, noir);
            fnv1a_f32(&mut h, fog.opacity);
            let ripple = eval_wet_puddle_ripple(
                Vec2::new(self.focal_position.x, self.focal_position.z),
                self.noir_time_s,
                noir.rain_intensity,
                noir.wetness,
            );
            fnv1a_vec3(&mut h, ripple.world_normal);
        }

        if let (Some(clock), Some(sky)) = (&self.celestial_clock, &self.sky_atmosphere) {
            fnv1a_u64(&mut h, 6);
            fnv1a_f32(&mut h, clock.day_of_year);
            fnv1a_f32(&mut h, clock.solar_time_hours);
            fnv1a_f32(&mut h, clock.latitude_deg);
            let eph = clock.ephemeris();
            let palette = evaluate_sky_palette(&eph, sky);
            fnv1a_f32(&mut h, eph.sun_elevation_rad);
            fnv1a_f32(&mut h, eph.sun_azimuth_rad);
            fnv1a_f32(&mut h, eph.daylight_factor);
            fnv1a_vec3(&mut h, palette.zenith_color);
            fnv1a_vec3(&mut h, palette.horizon_color);
        }

        if let Some(director) = &self.world_director {
            fnv1a_u64(&mut h, 7);
            fnv1a_u64(&mut h, director.tick());
            fnv1a_u64(&mut h, director.actor_count() as u64);
            for tier in [
                DirectorTier::Tier0FullActive,
                DirectorTier::Tier1ThrottledAnim,
                DirectorTier::Tier2InstancedProxy,
                DirectorTier::Tier3BackgroundSim,
            ] {
                for actor_id in director.actors_in_tier(tier) {
                    if let Some(actor) = director.actor(actor_id) {
                        fnv1a_u64(&mut h, actor.id.0);
                        fnv1a_u64(&mut h, u64::from(actor.tier as u8));
                        fnv1a_vec3(&mut h, actor.position);
                        fnv1a_vec3(&mut h, actor.velocity);
                        fnv1a_u64(&mut h, actor.last_sim_tick);
                    }
                }
            }
        }

        if !self.combatants.is_empty() {
            fnv1a_u64(&mut h, 8);
            fnv1a_u64(&mut h, self.combatants.len() as u64);
            for (node_id, c) in &self.combatants {
                fnv1a_u64(&mut h, pack_node_id(*node_id));
                fnv1a_u64(&mut h, c.abilities.tick);
                for (name, attr) in &c.abilities.attributes.attributes {
                    fnv1a_bytes(&mut h, name.as_bytes());
                    fnv1a_f64(&mut h, attr.base);
                    fnv1a_f64(&mut h, attr.current);
                }
                fnv1a_u64(&mut h, c.duel.tick);
                fnv1a_f64(&mut h, c.duel.hp);
                fnv1a_f64(&mut h, c.duel.atb.current);
                fnv1a_f64(&mut h, c.duel.posture.current);
                for part in &c.duel.boss_parts {
                    fnv1a_bytes(&mut h, part.id.as_bytes());
                    fnv1a_f64(&mut h, part.hp);
                    fnv1a_u64(&mut h, u64::from(part.broken));
                }
            }
        }

        if let Some(rig) = &self.camera_rig {
            fnv1a_u64(&mut h, 9);
            let out = rig.last_output();
            fnv1a_vec3(&mut h, out.position);
            fnv1a_quat(&mut h, out.rotation);
            fnv1a_vec3(&mut h, out.look_target);
            fnv1a_f32(&mut h, out.fov_deg);
            fnv1a_f32(&mut h, out.effective_arm_length);
            fnv1a_u64(&mut h, out.locked_target.unwrap_or(0));
        }

        h
    }
}

// ============================================================================
// Subsystem Hydrators
// ============================================================================

fn hydrate_physics_world(scene: &IrScene) -> PhysicsWorldState {
    let mut world = PhysicsWorldState::new();
    for node in scene.nodes.values() {
        if let Some(shape) = crate::runtime::static_box::StaticBox::from_node(node) {
            let (min, max) = shape.aabb();
            world.add_static_aabb(min, max);
        }
    }
    world
}

fn hydrate_skate_world(scene: &IrScene) -> Option<SkateWorld> {
    let has_skate_knobs = scene.feel_overrides.keys().any(|k| k.starts_with("skate."));
    let skater_node = scene.nodes.values().find(|n| {
        n.class_name == "SkateController"
            || has_group(n, "skaters")
            || n.name.to_ascii_lowercase().contains("skater")
    });
    let has_skate_district = scene.nodes.values().any(|n| has_group(n, "skate_district"));

    if !has_skate_knobs && skater_node.is_none() && !has_skate_district {
        return None;
    }

    let mut tuning = SkateTuning::default();
    if let Some(node) = skater_node {
        if let Some(v) = prop_f32(node, "max_speed") {
            let _ = tuning.apply_feel_spec_knob("skate.max_speed", f64::from(v));
        }
        if let Some(v) = prop_f32(node, "pop_impulse") {
            let _ = tuning.apply_feel_spec_knob("skate.pop_impulse", f64::from(v));
        }
    }
    for (key, val) in &scene.feel_overrides {
        if key.starts_with("skate.") {
            let _ = tuning.apply_feel_spec_knob(key, *val);
        }
    }

    let mut world = SkateWorld::new(tuning);

    if let Some(node) = skater_node {
        if let Some(pos) = prop_vec3(node, "position") {
            world.board.position = pos;
        }
        if prop_str(node, "stance").is_some_and(|s| s.eq_ignore_ascii_case("goofy")) {
            world.board.stance = Stance::Goofy;
        }
    }
    if let Some(&goofy_flag) = scene.feel_overrides.get("skate.stance_goofy") {
        world.board.stance = if goofy_flag >= 0.5 {
            Stance::Goofy
        } else {
            Stance::Regular
        };
    }

    if let Some(ground_node) = scene.nodes.values().find(|n| {
        n.class_name == "StaticBody3D"
            && (has_group(n, "street") || has_group(n, "bowl") || has_group(n, "plaza"))
    }) && let Some(mat_name) = prop_str(ground_node, "surface_material")
    {
        world.set_surface(parse_surface_material(mat_name));
    }

    let mut next_rail_id = 1_u32;
    for node in scene.nodes.values() {
        let pts = prop_vec3_array(node, "grind_spline");
        if pts.len() < 2 {
            continue;
        }
        let radius = prop_f32(node, "rail_radius_m").unwrap_or(0.05).max(0.01);
        let surface = prop_str(node, "surface_material")
            .map_or(SurfaceMaterial::MetalRail, parse_surface_material);
        for seg in pts.windows(2) {
            world.add_rail(GrindSpline::new(
                next_rail_id,
                seg[0],
                seg[1],
                radius,
                surface,
            ));
            next_rail_id = next_rail_id.saturating_add(1);
        }
    }

    Some(world)
}

fn parse_surface_material(name: &str) -> SurfaceMaterial {
    match name.to_ascii_lowercase().as_str() {
        "coralstone" | "coral_stone" => SurfaceMaterial::CoralStone,
        "granite" => SurfaceMaterial::Granite,
        "marble" => SurfaceMaterial::Marble,
        "brick" => SurfaceMaterial::Brick,
        "metalrail" | "metal_rail" => SurfaceMaterial::MetalRail,
        _ => SurfaceMaterial::AsphaltSmooth,
    }
}

fn is_sable_node(n: &IrNode) -> bool {
    let class_l = n.class_name.to_ascii_lowercase();
    let name_l = n.name.to_ascii_lowercase();
    class_l.contains("sablespinner")
        || class_l.contains("sable")
        || name_l.contains("sable")
        || name_l.contains("spinner")
        || has_group(n, "sable")
        || has_group(n, "patrol_craft")
}

fn is_kite_node(n: &IrNode) -> bool {
    let class_l = n.class_name.to_ascii_lowercase();
    let name_l = n.name.to_ascii_lowercase();
    class_l.contains("kitedrone")
        || class_l.contains("kite")
        || name_l.contains("kite")
        || has_group(n, "drone")
        || has_group(n, "hover_drone")
        || has_group(n, "kite")
        || has_group(n, "drones")
}

fn is_dystopia_context(scene: &IrScene) -> bool {
    let scene_l = scene.name.to_ascii_lowercase();
    scene_l.contains("dystopia")
        || scene_l.contains("codenull")
        || scene.nodes.values().any(|n| {
            let name_l = n.name.to_ascii_lowercase();
            let class_l = n.class_name.to_ascii_lowercase();
            name_l.contains("dystopia") || class_l.contains("dystopia") || has_group(n, "dystopia")
        })
}

fn hydrate_sable_and_kite(
    scene: &IrScene,
) -> (Option<SableSpinnerRig>, Option<KiteDroneController>) {
    let has_sable_knobs = scene.feel_overrides.keys().any(|k| k.starts_with("sable."));
    let has_kite_knobs = scene.feel_overrides.keys().any(|k| k.starts_with("kite."));
    let sable_node = scene.nodes.values().find(|n| is_sable_node(n));
    let kite_node = scene.nodes.values().find(|n| is_kite_node(n));
    let dystopia = is_dystopia_context(scene);

    if !has_sable_knobs
        && !has_kite_knobs
        && sable_node.is_none()
        && kite_node.is_none()
        && !dystopia
    {
        return (None, None);
    }

    let mut sable_feel = SableSpinnerFeelSpec::default();
    let mut initial_pos = Vec3::new(0.0, sable_feel.target_hover_altitude_m, 0.0);
    let mut initial_rot = Quat::IDENTITY;

    if let Some(node) = sable_node {
        if let Some(pos) = prop_vec3(node, "position") {
            initial_pos = pos;
        }
        if let Some(rot) = prop_quat(node, "rotation") {
            initial_rot = rot;
        }
        if let Some(v) = prop_f32(node, "mass_kg") {
            sable_feel.mass_kg = v.max(1.0);
        }
        if let Some(v) = prop_f32(node, "max_speed_mps") {
            let _ = sable_feel.apply_knob("sable.cruise_speed_mps", f64::from(v));
        }
        if let Some(v) = prop_f32(node, "boost_speed_mps") {
            let _ = sable_feel.apply_knob("sable.overdrive_max_speed_mps", f64::from(v));
        }
        if let Some(v) = prop_f32(node, "hover_height_m") {
            sable_feel.target_hover_altitude_m = v.clamp(0.25, 20.0);
            sable_feel.min_hover_altitude_m = sable_feel
                .min_hover_altitude_m
                .min(sable_feel.target_hover_altitude_m);
        }
    }

    for (key, val) in &scene.feel_overrides {
        if key.starts_with("sable.") {
            let _ = sable_feel.apply_knob(key, *val);
        }
    }

    let mut spinner = SableSpinnerRig::new(initial_pos, sable_feel);
    spinner.rotation = initial_rot;

    let mut kite_feel = KiteDroneFeelSpec::default();
    if let Some(node) = kite_node {
        if let Some(v) =
            prop_f32(node, "boost_speed_mps").or_else(|| prop_f32(node, "cruise_speed_mps"))
        {
            let _ = kite_feel.apply_knob("kite.max_speed_mps", f64::from(v));
        }
        if let Some(v) = prop_f32(node, "dock_range_m") {
            kite_feel.dock_capture_radius_m = v.clamp(0.5, 25.0);
        }
    }
    for (key, val) in &scene.feel_overrides {
        if key.starts_with("kite.") {
            let _ = kite_feel.apply_knob(key, *val);
        }
    }
    if !has_sable_knobs && sable_node.is_none() && !dystopia {
        // A standalone drone owns its spawn. A camera named for it cannot
        // supply the spawn or introduce an invisible parent vehicle.
        let anchor = kite_node
            .and_then(|n| prop_vec3(n, "position"))
            .unwrap_or_default();
        kite_feel.dock_offset_local = Vec3::ZERO;
        return (None, Some(KiteDroneController::new(anchor, kite_feel)));
    }
    // A Sable rig includes its docked companion, even in feel-only scenes.
    let drone = KiteDroneController::new(spinner.position, kite_feel);
    (Some(spinner), Some(drone))
}

fn hydrate_water(scene: &IrScene) -> Option<(OceanWaveField, WaterFeelSpec)> {
    let has_water_knobs = scene.feel_overrides.keys().any(|k| k.starts_with("water."));
    let water_node = scene.nodes.values().find(|n| {
        n.class_name == "OceanWater3D"
            || n.class_name == "WaterSurface3D"
            || has_group(n, "water")
            || prop_str(n, "material_kind") == Some("water")
    });

    if !has_water_knobs && water_node.is_none() {
        return None;
    }

    let mut spec = WaterFeelSpec::default();
    let mut ocean = OceanWaveField::default();

    if let Some(node) = water_node {
        if let Some(pos) = prop_vec3(node, "position") {
            ocean.base_level = pos.y;
        }
        if let Some(v) = prop_f32(node, "wind_speed") {
            spec.wind_speed = v.clamp(0.0, 35.0);
        }
        if let Some(v) = prop_f32(node, "swell_height") {
            spec.swell_height = v.clamp(0.0, 4.0);
        }
        if let Some(v) = prop_f32(node, "choppiness") {
            spec.choppiness = v.clamp(0.0, 1.5);
        }
        if let Some(v) = prop_f32(node, "jerlov_turbidity") {
            spec.jerlov_turbidity = v.clamp(0.0, 1.0);
        }
        if let Some(v) = prop_f32(node, "foam_threshold") {
            spec.foam_threshold = v.clamp(0.3, 1.0);
        }
        if let Some(v) = prop_f32(node, "buoyancy_damping") {
            spec.buoyancy_damping = v.clamp(0.1, 10.0);
        }
    }

    for (key, val) in &scene.feel_overrides {
        apply_water_knob(&mut spec, key, *val);
    }

    spec.apply_to_ocean(&mut ocean);
    Some((ocean, spec))
}

fn apply_water_knob(spec: &mut WaterFeelSpec, key: &str, value: f64) {
    if !value.is_finite() {
        return;
    }
    let v = value as f32;
    match key {
        "water.wind_speed" => spec.wind_speed = v.clamp(0.0, 35.0),
        "water.swell_height" => spec.swell_height = v.clamp(0.0, 4.0),
        "water.choppiness" => spec.choppiness = v.clamp(0.0, 1.5),
        "water.jerlov_turbidity" => spec.jerlov_turbidity = v.clamp(0.0, 1.0),
        "water.foam_threshold" => spec.foam_threshold = v.clamp(0.3, 1.0),
        "water.buoyancy_damping" => spec.buoyancy_damping = v.clamp(0.1, 10.0),
        _ => {}
    }
}

type HydratedNoirTuple = (
    NoirAtmosphereConfig,
    NoirDetailRangeCuller,
    NoirFeelSpec,
    NoirSearchlight,
    Vec<(u64, NoirDetailKind, Vec3)>,
);

fn hydrate_noir(scene: &IrScene) -> Option<HydratedNoirTuple> {
    let has_noir_knobs = scene.feel_overrides.keys().any(|k| k.starts_with("noir."));
    let noir_node = scene.nodes.values().find(|n| {
        n.class_name.to_ascii_lowercase().contains("noiratmosphere")
            || n.name.to_ascii_lowercase().contains("noir")
            || has_group(n, "noir")
            || n.properties.contains_key("wet_ssr_enabled")
            || n.properties.contains_key("puddle_coverage")
    });

    if !has_noir_knobs && noir_node.is_none() {
        return None;
    }

    let mut spec = NoirFeelSpec::default();
    let mut tier = NoirQualityTier::High;
    let mut custom_fog_color = None;
    let mut custom_horizon_color = None;
    let mut custom_puddle_coverage = None;

    if let Some(node) = noir_node {
        if let Some(v) = prop_f32(node, "fog_density") {
            spec.fog_density = v.clamp(0.0005, 0.015);
        }
        if let Some(v) = prop_f32(node, "fog_height_falloff") {
            spec.fog_height_falloff = v.clamp(0.002, 0.10);
        }
        if let Some(v) = prop_f32(node, "ground_glow_inscatter") {
            spec.ground_glow_inscatter = v.clamp(0.0, 1.0);
        }
        if let Some(v) = prop_f32(node, "rain_intensity") {
            spec.rain_intensity = v.clamp(0.0, 1.5);
        }
        if let Some(v) = prop_f32(node, "wetness") {
            spec.wetness = v.clamp(0.0, 1.0);
        }
        if let Some(v) = prop_f32(node, "puddle_ripple_intensity") {
            spec.puddle_ripple_intensity = v.clamp(0.0, 2.0);
        }
        if let Some(q) = prop_str(node, "quality_tier") {
            tier = parse_noir_quality_tier(q);
        }
        custom_fog_color = prop_color_rgb(node, "fog_color");
        custom_horizon_color = prop_color_rgb(node, "horizon_color");
        custom_puddle_coverage = prop_f32(node, "puddle_coverage");
    }

    for (key, val) in &scene.feel_overrides {
        apply_noir_knob(&mut spec, key, *val);
    }

    let mut cfg = spec.to_atmosphere_config();
    if let Some(fc) = custom_fog_color {
        cfg.fog_color = fc;
    }
    if let Some(hc) = custom_horizon_color {
        cfg.horizon_color = hc;
    }
    if let Some(pc) = custom_puddle_coverage {
        cfg.puddle_coverage = pc.clamp(0.0, 1.0);
    }

    let culler = spec.to_culler(tier);
    let mut searchlight = NoirSearchlight {
        intensity: spec.searchlight_intensity.clamp(0.0, 5.0),
        ..NoirSearchlight::default()
    };
    if let Some(light_node) = scene
        .nodes
        .values()
        .find(|n| n.class_name == "SpotLight3D" || has_group(n, "searchlight"))
    {
        if let Some(pos) = prop_vec3(light_node, "position") {
            searchlight.origin = pos;
        }
        if let Some(col) = prop_color_rgb(light_node, "light_color") {
            searchlight.color = col;
        }
        if let Some(range) = prop_f32(light_node, "spot_range") {
            searchlight.range_m = range.max(1.0);
        }
        if let Some(angle_deg) = prop_f32(light_node, "spot_angle") {
            searchlight.cone_tan = angle_deg.clamp(1.0, 80.0).to_radians().tan();
        }
        if let Some(energy) = prop_f32(light_node, "light_energy")
            && !scene
                .feel_overrides
                .contains_key("noir.searchlight_intensity")
        {
            searchlight.intensity = energy.clamp(0.0, 5.0);
        }
    }

    let mut tracked = Vec::new();
    for (node_id, node) in &scene.nodes {
        if let Some(pos) = prop_vec3(node, "position") {
            let kind = if node.class_name.contains("Light") || has_group(node, "neon") {
                NoirDetailKind::NeonSign
            } else {
                NoirDetailKind::BuildingDetail
            };
            tracked.push((pack_node_id(*node_id), kind, pos));
        }
    }

    Some((cfg, culler, spec, searchlight, tracked))
}

fn parse_noir_quality_tier(tier: &str) -> NoirQualityTier {
    match tier.to_ascii_lowercase().as_str() {
        "ultra" => NoirQualityTier::Ultra,
        "medium" => NoirQualityTier::Medium,
        "low" => NoirQualityTier::Low,
        "batterysaver" | "battery_saver" => NoirQualityTier::BatterySaver,
        _ => NoirQualityTier::High,
    }
}

fn apply_noir_knob(spec: &mut NoirFeelSpec, key: &str, value: f64) {
    if !value.is_finite() {
        return;
    }
    let v = value as f32;
    match key {
        "noir.fog_density" => spec.fog_density = v.clamp(0.0005, 0.015),
        "noir.fog_height_falloff" => spec.fog_height_falloff = v.clamp(0.002, 0.10),
        "noir.ground_glow_inscatter" => spec.ground_glow_inscatter = v.clamp(0.0, 1.0),
        "noir.rain_intensity" => spec.rain_intensity = v.clamp(0.0, 1.5),
        "noir.wetness" => spec.wetness = v.clamp(0.0, 1.0),
        "noir.puddle_ripple_intensity" => spec.puddle_ripple_intensity = v.clamp(0.0, 2.0),
        "noir.searchlight_intensity" => spec.searchlight_intensity = v.clamp(0.0, 5.0),
        "noir.detail_range_scale" => spec.detail_range_scale = v.clamp(0.5, 3.0),
        _ => {}
    }
}

fn hydrate_celestial(
    scene: &IrScene,
) -> Option<(CelestialClock, SkyAtmosphereConfig, CelestialFeelSpec)> {
    let has_celestial_knobs = scene
        .feel_overrides
        .keys()
        .any(|k| k.starts_with("celestial."));
    let env_node = scene
        .nodes
        .values()
        .find(|n| n.class_name == "WorldEnvironment");

    if !has_celestial_knobs && env_node.is_none() {
        return None;
    }

    let mut spec = CelestialFeelSpec::default();
    if let Some(node) = env_node {
        if node.name.to_ascii_lowercase().contains("noir")
            && prop_f32(node, "solar_time_hours").is_none()
            && !scene
                .feel_overrides
                .contains_key("celestial.solar_time_hours")
        {
            spec.solar_time_hours = 23.5;
        }
        if let Some(v) = prop_f32(node, "solar_time_hours") {
            spec.solar_time_hours = v.clamp(0.0, 24.0);
        }
        if let Some(v) = prop_f32(node, "day_of_year") {
            spec.day_of_year = v.clamp(1.0, 365.0);
        }
        if let Some(v) = prop_f32(node, "latitude_deg") {
            spec.latitude_deg = v.clamp(-85.0, 85.0);
        }
        if let Some(v) = prop_f32(node, "turbidity") {
            spec.turbidity = v.clamp(1.0, 10.0);
        }
        if let Some(v) = prop_f32(node, "rayleigh_scale") {
            spec.rayleigh_scale = v.clamp(0.2, 2.5);
        }
        if let Some(v) = prop_f32(node, "mie_anisotropy") {
            spec.mie_anisotropy = v.clamp(0.0, 0.95);
        }
        if let Some(v) = prop_f32(node, "star_brightness") {
            spec.star_brightness = v.clamp(0.0, 3.0);
        }
    }

    for (key, val) in &scene.feel_overrides {
        apply_celestial_knob(&mut spec, key, *val);
    }

    let mut clock = spec.to_clock();
    if let Some(&scale) = scene.feel_overrides.get("celestial.time_scale")
        && scale.is_finite()
    {
        clock.time_scale = scale as f32;
    }
    let sky = spec.to_atmosphere_config();
    Some((clock, sky, spec))
}

fn apply_celestial_knob(spec: &mut CelestialFeelSpec, key: &str, value: f64) {
    if !value.is_finite() {
        return;
    }
    let v = value as f32;
    match key {
        "celestial.solar_time_hours" => spec.solar_time_hours = v.clamp(0.0, 24.0),
        "celestial.day_of_year" => spec.day_of_year = v.clamp(1.0, 365.0),
        "celestial.latitude_deg" => spec.latitude_deg = v.clamp(-85.0, 85.0),
        "celestial.turbidity" => spec.turbidity = v.clamp(1.0, 10.0),
        "celestial.rayleigh_scale" => spec.rayleigh_scale = v.clamp(0.2, 2.5),
        "celestial.mie_anisotropy" => spec.mie_anisotropy = v.clamp(0.0, 0.95),
        "celestial.star_brightness" => spec.star_brightness = v.clamp(0.0, 3.0),
        _ => {}
    }
}

fn hydrate_world_director(scene: &IrScene) -> Option<WorldDirector> {
    let has_wd_knobs = scene
        .feel_overrides
        .keys()
        .any(|k| k.starts_with("world_director."));
    let wd_node = scene.nodes.values().find(|n| {
        n.class_name == "WorldDirector"
            || n.name == "WorldDirector"
            || has_group(n, "world_director")
            || has_group(n, "ai_director")
    });

    if !has_wd_knobs && wd_node.is_none() {
        return None;
    }

    let mut cfg = WorldDirectorConfig::default();
    if let Some(node) = wd_node {
        if let Some(v) = prop_f32(node, "tier0_promote_radius") {
            cfg.tier0.promote_radius = v.max(0.0);
        }
        if let Some(v) = prop_f32(node, "tier0_demote_radius") {
            cfg.tier0.demote_radius = v.max(0.0);
        }
        if let Some(v) = prop_f32(node, "tier1_promote_radius") {
            cfg.tier1.promote_radius = v.max(0.0);
        }
        if let Some(v) = prop_f32(node, "tier1_demote_radius") {
            cfg.tier1.demote_radius = v.max(0.0);
        }
        if let Some(v) = prop_f32(node, "tier2_promote_radius") {
            cfg.tier2.promote_radius = v.max(0.0);
        }
        if let Some(v) = prop_f32(node, "tier2_demote_radius") {
            cfg.tier2.demote_radius = v.max(0.0);
        }
        if let Some(v) = prop_f32(node, "frustum_fov_cos") {
            cfg.frustum_fov_cos = v.clamp(-1.0, 1.0);
        }
        if let Some(v) = prop_f32(node, "out_of_frustum_distance_scale") {
            cfg.out_of_frustum_distance_scale = v.clamp(1.0, 4.0);
        }
        if let Some(v) = prop_f64(node, "max_promotions_per_tick")
            && v.is_finite()
            && v >= 1.0
        {
            cfg.max_promotions_per_tick = v as usize;
        }
        if let Some(v) = prop_f64(node, "max_demotions_per_tick")
            && v.is_finite()
            && v >= 1.0
        {
            cfg.max_demotions_per_tick = v as usize;
        }
    }

    for (key, val) in &scene.feel_overrides {
        apply_world_director_knob(&mut cfg, key, *val);
    }

    cfg.tier0 = TierHysteresisBand::new(cfg.tier0.promote_radius, cfg.tier0.demote_radius);
    cfg.tier1 = TierHysteresisBand::new(cfg.tier1.promote_radius, cfg.tier1.demote_radius);
    cfg.tier2 = TierHysteresisBand::new(cfg.tier2.promote_radius, cfg.tier2.demote_radius);

    let mut director = WorldDirector::new(cfg);
    for (node_id, node) in &scene.nodes {
        if !is_directed_npc_or_enemy(node) {
            continue;
        }
        let pos = prop_vec3(node, "position").unwrap_or(Vec3::ZERO);
        let mut actor = DirectedActor::new(
            DirectedActorId(pack_node_id(*node_id)),
            node.name.clone(),
            pos,
            None,
        );
        if let Some(tier_str) = prop_str(node, "ai_tier") {
            actor.tier = parse_director_tier(tier_str);
        }
        for key in ["gas_health", "htn_root_task", "combat_slot_kind"] {
            if let Some(val) = node.properties.get(key) {
                actor.persistent_state.insert(key.to_string(), val.clone());
            }
        }
        director.register_actor(actor);
    }

    Some(director)
}

fn is_directed_npc_or_enemy(node: &IrNode) -> bool {
    if is_boss_part_node(node) || has_group(node, "players") {
        return false;
    }
    let name_l = node.name.to_ascii_lowercase();
    has_group(node, "enemies")
        || has_group(node, "ai_crowd")
        || has_group(node, "boss")
        || has_group(node, "npc")
        || has_group(node, "allies")
        || has_group(node, "companion")
        || has_group(node, "turret")
        || name_l.contains("enemy")
        || name_l.contains("raider")
        || name_l.contains("archer")
        || name_l.contains("sentinel")
        || name_l.contains("boss")
        || name_l.contains("npc")
}

fn parse_director_tier(s: &str) -> DirectorTier {
    match s {
        "Tier0FullActive" => DirectorTier::Tier0FullActive,
        "Tier1ThrottledAnim" => DirectorTier::Tier1ThrottledAnim,
        "Tier2InstancedProxy" => DirectorTier::Tier2InstancedProxy,
        _ => DirectorTier::Tier3BackgroundSim,
    }
}

fn apply_world_director_knob(cfg: &mut WorldDirectorConfig, key: &str, value: f64) {
    if !value.is_finite() {
        return;
    }
    let v = value as f32;
    match key {
        "world_director.tier0_promote_radius" => cfg.tier0.promote_radius = v.max(0.0),
        "world_director.tier0_demote_radius" => cfg.tier0.demote_radius = v.max(0.0),
        "world_director.tier1_promote_radius" => cfg.tier1.promote_radius = v.max(0.0),
        "world_director.tier1_demote_radius" => cfg.tier1.demote_radius = v.max(0.0),
        "world_director.tier2_promote_radius" => cfg.tier2.promote_radius = v.max(0.0),
        "world_director.tier2_demote_radius" => cfg.tier2.demote_radius = v.max(0.0),
        "world_director.out_of_frustum_distance_scale" => {
            cfg.out_of_frustum_distance_scale = v.clamp(1.0, 4.0);
        }
        "world_director.max_promotions_per_tick" if value >= 1.0 => {
            cfg.max_promotions_per_tick = value as usize;
        }
        "world_director.max_demotions_per_tick" if value >= 1.0 => {
            cfg.max_demotions_per_tick = value as usize;
        }
        _ => {}
    }
}

fn is_boss_part_node(node: &IrNode) -> bool {
    has_group(node, "boss_part")
        || node.name.starts_with("BossPart")
        || node.class_name.starts_with("BossPart")
}

fn is_combatant_node(node: &IrNode) -> bool {
    if is_boss_part_node(node) {
        return false;
    }
    let name_l = node.name.to_ascii_lowercase();
    let class_l = node.class_name.to_ascii_lowercase();
    has_group(node, "gas_combatant")
        || has_group(node, "hero")
        || has_group(node, "boss")
        || has_group(node, "enemies")
        || matches!(
            node.name.as_str(),
            "PlayerHero" | "GiantBoss" | "TekkamanMechaHero" | "DobraiGuardianBoss"
        )
        || matches!(
            node.class_name.as_str(),
            "PlayerHero" | "GiantBoss" | "TekkamanMechaHero"
        )
        || name_l.contains("hero")
        || class_l.contains("hero")
        || node.properties.contains_key("gas_abilities")
        || node.properties.contains_key("gas_health")
        || node.properties.contains_key("posture_max")
}

fn hydrate_combatants(scene: &IrScene) -> BTreeMap<NodeId, HydratedCombatant> {
    let mut map = BTreeMap::new();

    for (&node_id, node) in &scene.nodes {
        if !is_combatant_node(node) {
            continue;
        }
        let is_hero = has_group(node, "hero")
            || has_group(node, "players")
            || node.name.to_ascii_lowercase().contains("hero");

        let max_hp = prop_f64(node, "gas_max_health")
            .or_else(|| prop_f64(node, "gas_health"))
            .or_else(|| {
                if is_hero {
                    scene.feel_overrides.get("hero.MaxHealth").copied()
                } else {
                    None
                }
            })
            .unwrap_or(100.0)
            .max(1.0);
        let hp = prop_f64(node, "gas_health")
            .or_else(|| {
                if is_hero {
                    scene.feel_overrides.get("hero.Health").copied()
                } else {
                    None
                }
            })
            .unwrap_or(max_hp)
            .clamp(0.0, max_hp);
        let max_mana = prop_f64(node, "gas_max_mana")
            .or_else(|| prop_f64(node, "gas_mana"))
            .or_else(|| {
                if is_hero {
                    scene.feel_overrides.get("hero.MaxMana").copied()
                } else {
                    None
                }
            })
            .unwrap_or(100.0)
            .max(0.0);
        let mana = prop_f64(node, "gas_mana")
            .or_else(|| {
                if is_hero {
                    scene.feel_overrides.get("hero.Mana").copied()
                } else {
                    None
                }
            })
            .unwrap_or(max_mana)
            .clamp(0.0, max_mana.max(1.0));
        let stamina = prop_f64(node, "gas_stamina")
            .or_else(|| {
                if is_hero {
                    scene.feel_overrides.get("hero.Stamina").copied()
                } else {
                    None
                }
            })
            .unwrap_or(100.0)
            .max(0.0);
        let attack = prop_f64(node, "gas_attack_power")
            .or_else(|| {
                if is_hero {
                    scene.feel_overrides.get("hero.AttackPower").copied()
                } else {
                    None
                }
            })
            .unwrap_or(10.0)
            .max(0.0);
        let defense = prop_f64(node, "gas_defense_power")
            .or_else(|| {
                if is_hero {
                    scene.feel_overrides.get("hero.DefensePower").copied()
                } else {
                    None
                }
            })
            .unwrap_or(5.0)
            .max(0.0);
        let move_speed = prop_f64(node, "move_speed")
            .or_else(|| {
                if is_hero {
                    scene.feel_overrides.get("hero.MoveSpeed").copied()
                } else {
                    None
                }
            })
            .unwrap_or(6.0)
            .max(0.0);

        let mut attrs = AttributeSet::new();
        attrs.define("MaxHealth", max_hp, 1.0, 100_000.0);
        attrs.define("Health", hp, 0.0, 100_000.0);
        attrs.bind_max_attribute("Health", "MaxHealth");
        attrs.define("MaxMana", max_mana, 0.0, 10_000.0);
        attrs.define("Mana", mana, 0.0, 10_000.0);
        attrs.bind_max_attribute("Mana", "MaxMana");
        attrs.define("Stamina", stamina, 0.0, 1_000.0);
        attrs.define("AttackPower", attack, 0.0, 10_000.0);
        attrs.define("DefensePower", defense, 0.0, 10_000.0);
        attrs.define("MoveSpeed", move_speed, 0.0, 200.0);

        let mut asc = AbilitySystemComponent::new(attrs);
        for tag in prop_string_array(node, "gas_tags") {
            asc.loose_tags.insert(GameplayTag::new(tag));
        }
        for ability_id in prop_string_array(node, "gas_abilities") {
            let mut spec = build_default_ability_spec(&ability_id);
            if has_group(node, "players") {
                encounter::configure(scene, &mut spec);
            }
            asc.grant_ability(spec);
        }

        let atb_bars = scene
            .feel_overrides
            .get("duel.atb_max_bars")
            .copied()
            .filter(|v| v.is_finite() && *v >= 1.0)
            .map_or(2, |v| v as u32);
        let atb_gain = scene
            .feel_overrides
            .get("duel.atb_passive_gain_per_tick")
            .copied()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.5);
        let atb = AtbGauge::new(atb_bars, 100.0, atb_gain);

        let posture_max = prop_f64(node, "posture_max")
            .or_else(|| scene.feel_overrides.get("duel.posture_max").copied())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(100.0);
        let deflect_ticks = scene
            .feel_overrides
            .get("duel.deflect_window_ticks")
            .copied()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map_or(8, |v| v as u32);
        let riposte_ticks = scene
            .feel_overrides
            .get("duel.riposte_window_ticks")
            .copied()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map_or(60, |v| v as u32);
        let mut posture = PostureState::new(posture_max, deflect_ticks, riposte_ticks);
        if let Some(&rec) = scene.feel_overrides.get("duel.posture_recovery_per_tick")
            && rec.is_finite()
            && rec >= 0.0
        {
            posture.recovery_per_tick = rec;
        }

        let mut duel = DuelState::new(max_hp, atb, posture);
        duel.hp = hp;
        if prop_str(node, "combat_stance").is_some_and(|s| s.eq_ignore_ascii_case("punisher"))
            || scene
                .feel_overrides
                .get("duel.stance_punisher")
                .is_some_and(|&v| v >= 0.5)
        {
            duel.switch_stance(CombatStance::Punisher);
        }

        let pos = prop_vec3(node, "position").unwrap_or(Vec3::ZERO).to_array();
        map.insert(
            node_id,
            HydratedCombatant {
                node_id,
                name: node.name.clone(),
                position: pos,
                abilities: asc,
                duel,
            },
        );
    }

    // Attach BossPart* nodes to their parent boss combatant (or standalone if orphaned).
    for (&part_node_id, part_node) in &scene.nodes {
        if !is_boss_part_node(part_node) {
            continue;
        }
        let part_id = prop_str(part_node, "part_id")
            .unwrap_or(part_node.name.as_str())
            .to_string();
        let part_max_hp = prop_f64(part_node, "part_max_hp")
            .or_else(|| prop_f64(part_node, "part_hp"))
            .unwrap_or(100.0);
        let part_hp = prop_f64(part_node, "part_hp")
            .unwrap_or(part_max_hp)
            .clamp(0.0, part_max_hp.max(1.0));
        let stagger_bonus = if prop_bool(part_node, "stagger_on_break").unwrap_or(false) {
            0.5
        } else {
            prop_f64(part_node, "weakpoint_mult").map_or(0.25, |m| (m - 1.0).max(0.0))
        };
        let mut part = BossPart::new(part_id, part_max_hp, stagger_bonus);
        part.hp = part_hp;

        if let Some(parent_id) = part_node.parent
            && let Some(parent_combatant) = map.get_mut(&parent_id)
        {
            parent_combatant.duel.add_boss_part(part);
        } else {
            let mut attrs = AttributeSet::new();
            attrs.define("MaxHealth", part_max_hp.max(1.0), 1.0, 100_000.0);
            attrs.define("Health", part_hp, 0.0, 100_000.0);
            attrs.bind_max_attribute("Health", "MaxHealth");
            let asc = AbilitySystemComponent::new(attrs);
            let mut duel =
                DuelState::new(part_max_hp, AtbGauge::default(), PostureState::default());
            duel.add_boss_part(part);
            let pos = prop_vec3(part_node, "position")
                .unwrap_or(Vec3::ZERO)
                .to_array();
            map.insert(
                part_node_id,
                HydratedCombatant {
                    node_id: part_node_id,
                    name: part_node.name.clone(),
                    position: pos,
                    abilities: asc,
                    duel,
                },
            );
        }
    }

    map
}

fn build_default_ability_spec(id: &str) -> GameplayAbilitySpec {
    GameplayAbilitySpec {
        id: id.to_string(),
        ability_level: 1,
        ability_tags: GameplayTagContainer::from_strs(&[&format!("Ability.{id}")]),
        activation_required_tags: GameplayTagContainer::new(),
        activation_blocked_tags: GameplayTagContainer::new(),
        cancel_abilities_with_tags: GameplayTagContainer::new(),
        cooldown_ticks: 30,
        cooldown_tags: GameplayTagContainer::new(),
        costs: Vec::new(),
        frame_data: AbilityFrameData {
            startup_ticks: 6,
            active_ticks: 4,
            recovery_ticks: 10,
            iframe_window: None,
            cancel_after_tick: Some(12),
            hitstop_ticks: 2,
        },
        on_activate_effects: Vec::new(),
        event_triggers: Vec::new(),
        effect_containers: BTreeMap::new(),
    }
}

fn determine_initial_focal_position(
    scene: &IrScene,
    skate: Option<&SkateWorld>,
    spinner: Option<&SableSpinnerRig>,
    combatants: &BTreeMap<NodeId, HydratedCombatant>,
) -> Vec3 {
    if let Some(sp) = spinner {
        return sp.position;
    }
    if let Some(sk) = skate {
        return sk.board.position;
    }
    if let Some(player_node) = scene
        .nodes
        .values()
        .find(|n| has_group(n, "players") || has_group(n, "hero"))
        && let Some(pos) = prop_vec3(player_node, "position")
    {
        return pos;
    }
    if let Some(first_c) = combatants.values().next() {
        return Vec3::from_array(first_c.position);
    }
    Vec3::ZERO
}

fn hydrate_camera_rig(
    scene: &IrScene,
    initial_focus: Vec3,
    physics_world: &PhysicsWorldState,
) -> Option<(CameraRig, Vec<LockOnTarget>)> {
    let spring_node = scene.nodes.values().find(|n| n.class_name == "SpringArm3D");
    let cam_node = scene
        .nodes
        .values()
        .find(|n| n.class_name == "Camera3D" && prop_bool(n, "current") == Some(true))
        .or_else(|| scene.nodes.values().find(|n| n.class_name == "Camera3D"));
    let has_cam_knobs = scene
        .feel_overrides
        .keys()
        .any(|k| k.starts_with("camera."));

    if spring_node.is_none() && cam_node.is_none() && !has_cam_knobs {
        return None;
    }

    let mut cfg = CameraRigConfig::default();

    if let Some(arm) = spring_node {
        if let Some(v) = prop_f32(arm, "desired_length").or_else(|| prop_f32(arm, "spring_length"))
        {
            cfg.spring_arm.desired_length = v.clamp(0.5, 50.0);
        }
        if let Some(v) = prop_f32(arm, "min_length") {
            cfg.spring_arm.min_length = v.clamp(0.1, cfg.spring_arm.desired_length);
        }
        if let Some(v) = prop_f32(arm, "margin") {
            cfg.spring_arm.probe_radius = v.clamp(0.02, 2.0);
        }
        if let Some(v) = prop_f32(arm, "recovery_speed") {
            cfg.spring_arm.recovery_speed = v.clamp(0.1, 30.0);
        }
        if let Some(v) = prop_f32(arm, "look_ahead_gain") {
            cfg.look_ahead_scale = v.clamp(0.0, 2.0);
        }
        if let Some(pos) = prop_vec3(arm, "position") {
            cfg.pivot_offset = pos;
        }
        if let Some(cone_deg) = prop_f32(arm, "z_target_cone_deg") {
            cfg.lock_on.acquire_cone_cos = cone_deg.clamp(5.0, 89.0).to_radians().cos();
        }
    } else if let Some(cam) = cam_node
        && let Some(pos) = prop_vec3(cam, "position")
    {
        cfg.pivot_offset = Vec3::new(0.0, pos.y.max(0.5), 0.0);
        cfg.spring_arm.desired_length = pos.z.abs().clamp(1.5, 30.0);
    }

    if let Some(cam) = cam_node
        && let Some(fov) = prop_f32(cam, "fov")
    {
        cfg.fov_base_deg = fov.clamp(30.0, 120.0);
    }

    for (key, val) in &scene.feel_overrides {
        apply_camera_knob(&mut cfg, key, *val);
    }

    let mut targets = Vec::new();
    for (&node_id, node) in &scene.nodes {
        if (has_group(node, "ztarget_target")
            || has_group(node, "boss")
            || has_group(node, "enemies"))
            && let Some(pos) = prop_vec3(node, "position")
        {
            let mut target = LockOnTarget::new(pack_node_id(node_id), pos);
            if has_group(node, "boss") {
                target.priority_bias = 0.25;
            }
            targets.push(target);
        }
    }

    let mut rig = CameraRig::new(cfg);
    let _ = rig.update(
        initial_focus,
        Vec3::ZERO,
        0.0,
        0.0,
        &targets,
        0.0,
        |origin, dir, max_dist| {
            physics_world
                .ray_cast_3d(origin, origin + dir * max_dist, 1)
                .map(|hit| hit.distance)
        },
    );

    Some((rig, targets))
}

fn apply_camera_knob(cfg: &mut CameraRigConfig, key: &str, value: f64) {
    if !value.is_finite() {
        return;
    }
    let v = value as f32;
    match key {
        "camera.arm_length" => cfg.spring_arm.desired_length = v.clamp(1.0, 25.0),
        "camera.arm_recovery_speed" => cfg.spring_arm.recovery_speed = v.clamp(0.5, 30.0),
        "camera.look_ahead_scale" => cfg.look_ahead_scale = v.clamp(0.0, 2.0),
        "camera.look_ahead_max_distance" => cfg.look_ahead_max_distance = v.clamp(0.0, 12.0),
        "camera.deadzone_radius" => cfg.deadzone_radius = v.clamp(0.0, 3.0),
        "camera.follow_smoothing" => cfg.follow_smoothing = v.clamp(1.0, 40.0),
        "camera.shake_decay_rate" => cfg.shake.decay_rate = v.clamp(0.1, 10.0),
        "camera.lock_on_acquire_distance" => cfg.lock_on.max_acquire_distance = v.clamp(4.0, 100.0),
        "camera.lock_on_retain_distance" => cfg.lock_on.max_retain_distance = v.clamp(5.0, 120.0),
        "camera.fov_base_deg" => cfg.fov_base_deg = v.clamp(35.0, 110.0),
        "camera.fov_speed_boost_deg" => cfg.fov_speed_boost_deg = v.clamp(0.0, 35.0),
        _ => {}
    }
}

// ============================================================================
// Property & Hashing Helpers
// ============================================================================

fn has_group(node: &IrNode, group: &str) -> bool {
    node.groups.iter().any(|g| g == group)
}

fn prop_f64(node: &IrNode, key: &str) -> Option<f64> {
    match node.properties.get(key) {
        Some(IrValue::F64(v)) if v.is_finite() => Some(*v),
        Some(IrValue::I64(n)) => Some(*n as f64),
        _ => None,
    }
}

fn prop_f32(node: &IrNode, key: &str) -> Option<f32> {
    prop_f64(node, key)
        .map(|v| v as f32)
        .filter(|v| v.is_finite())
}

fn prop_bool(node: &IrNode, key: &str) -> Option<bool> {
    match node.properties.get(key) {
        Some(IrValue::Bool(b)) => Some(*b),
        _ => None,
    }
}

fn prop_str<'a>(node: &'a IrNode, key: &str) -> Option<&'a str> {
    match node.properties.get(key) {
        Some(IrValue::String(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn prop_vec3(node: &IrNode, key: &str) -> Option<Vec3> {
    match node.properties.get(key) {
        Some(IrValue::Vec3([x, y, z])) if x.is_finite() && y.is_finite() && z.is_finite() => {
            Some(Vec3::new(*x, *y, *z))
        }
        _ => None,
    }
}

fn prop_quat(node: &IrNode, key: &str) -> Option<Quat> {
    match node.properties.get(key) {
        Some(IrValue::Quat([x, y, z, w]))
            if x.is_finite() && y.is_finite() && z.is_finite() && w.is_finite() =>
        {
            let q = Quat::from_xyzw(*x, *y, *z, *w);
            if q.length_squared() > 1e-6 {
                Some(q.normalize())
            } else {
                Some(Quat::IDENTITY)
            }
        }
        _ => None,
    }
}

fn prop_color_rgb(node: &IrNode, key: &str) -> Option<Vec3> {
    match node.properties.get(key) {
        Some(IrValue::Color([r, g, b, _])) if r.is_finite() && g.is_finite() && b.is_finite() => {
            Some(Vec3::new(*r, *g, *b))
        }
        _ => None,
    }
}

fn prop_string_array(node: &IrNode, key: &str) -> Vec<String> {
    match node.properties.get(key) {
        Some(IrValue::Array(items)) => items
            .iter()
            .filter_map(|item| match item {
                IrValue::String(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn prop_vec3_array(node: &IrNode, key: &str) -> Vec<Vec3> {
    match node.properties.get(key) {
        Some(IrValue::Array(items)) => items
            .iter()
            .filter_map(|item| match item {
                IrValue::Vec3([x, y, z]) if x.is_finite() && y.is_finite() && z.is_finite() => {
                    Some(Vec3::new(*x, *y, *z))
                }
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn fnv1a_bytes(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn fnv1a_u64(hash: &mut u64, v: u64) {
    fnv1a_bytes(hash, &v.to_le_bytes());
}

fn fnv1a_f32(hash: &mut u64, v: f32) {
    let bits = if v.is_nan() {
        0x7FC0_0000
    } else if v == 0.0 {
        0
    } else {
        v.to_bits()
    };
    fnv1a_u64(hash, u64::from(bits));
}

fn fnv1a_f64(hash: &mut u64, v: f64) {
    let bits = if v.is_nan() {
        0x7FF8_0000_0000_0000
    } else if v == 0.0 {
        0
    } else {
        v.to_bits()
    };
    fnv1a_u64(hash, bits);
}

fn fnv1a_vec3(hash: &mut u64, v: Vec3) {
    fnv1a_f32(hash, v.x);
    fnv1a_f32(hash, v.y);
    fnv1a_f32(hash, v.z);
}

fn fnv1a_quat(hash: &mut u64, q: Quat) {
    fnv1a_f32(hash, q.x);
    fnv1a_f32(hash, q.y);
    fnv1a_f32(hash, q.z);
    fnv1a_f32(hash, q.w);
}

// ============================================================================
// Unit Tests Across All 7 Flagship `.fscn` Templates
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const HAVANA_FSCN: &str = include_str!("../../../templates/skate-sandbox/havana_1960s.fscn");
    const KRAKATOA_FSCN: &str =
        include_str!("../../../templates/skate-sandbox/krakatoa_eruption.fscn");
    const ATLANTIS_FSCN: &str =
        include_str!("../../../templates/skate-sandbox/atlantis_egypt_saucers.fscn");
    const ATHENS_FSCN: &str =
        include_str!("../../../templates/skate-sandbox/ancient_athens_hills.fscn");
    const COMBAT_ARENA_FSCN: &str = include_str!("../../../templates/hyper-rpg/combat_arena.fscn");
    const ORBITAL_COMBAT_FSCN: &str =
        include_str!("../../../templates/tekkajem-orbital-mecha/orbital_combat.fscn");
    const CODE_NULL_FSCN: &str =
        include_str!("../../../templates/dystopia-noir/code_null_city.fscn");

    fn assert_receipt_finite(receipt: &SessionTelemetryReceipt) {
        assert!(
            receipt.camera_pos.iter().all(|c| c.is_finite()),
            "camera_pos must be finite: {:?}",
            receipt.camera_pos
        );
        if let Some(wh) = receipt.water_height_at_origin {
            assert!(
                wh.is_finite(),
                "water_height_at_origin must be finite: {wh}"
            );
        }
        if let Some(df) = receipt.sky_daylight_factor {
            assert!(
                df.is_finite() && (0.0..=1.0).contains(&df),
                "sky_daylight_factor must be finite in [0, 1]: {df}"
            );
        }
        assert!(receipt.dt_seconds.is_finite() && receipt.dt_seconds > 0.0);
        assert_ne!(receipt.state_hash_u64, 0);
    }

    fn assert_template_deterministic_120hz(
        fscn: &str,
    ) -> (HydratedGameSession, SessionTelemetryReceipt) {
        let mut session_a = HydratedGameSession::from_fscn_str(fscn).expect("valid .fscn");
        let mut session_b = HydratedGameSession::from_fscn_str(fscn).expect("valid .fscn");

        let receipt_a = session_a.run_headless_ticks(120);
        let receipt_b = session_b.run_headless_ticks(120);

        assert_eq!(receipt_a.frame_count, 120);
        assert_eq!(
            receipt_a, receipt_b,
            "120 Hz simulation must be bit-deterministic"
        );
        assert_receipt_finite(&receipt_a);
        (session_a, receipt_a)
    }

    #[test]
    fn hydrate_and_step_havana_1960s_120_ticks() {
        let (session, receipt) = assert_template_deterministic_120hz(HAVANA_FSCN);

        for expected in [
            "SkateWorld",
            "OceanWaveField",
            "WaterFeelSpec",
            "CelestialClock",
            "SkyAtmosphereConfig",
            "CameraRig",
        ] {
            assert!(
                receipt.active_subsystems.iter().any(|s| s == expected),
                "missing subsystem {expected} in {:?}",
                receipt.active_subsystems
            );
        }

        let skate = session.skate_world.as_ref().unwrap();
        assert_eq!(skate.tick, 120);
        assert!((skate.tuning.max_speed - 11.5).abs() < 1e-5);
        assert!((skate.tuning.pop_impulse - 5.4).abs() < 1e-5);
        assert_eq!(skate.board.stance, Stance::Regular);
        assert_eq!(
            skate.rails.len(),
            2,
            "MaleconSeawallLedge has 2 spline segments"
        );

        let ocean = session.ocean_wave_field.as_ref().unwrap();
        assert!((ocean.base_level - (-1.2)).abs() < 1e-5);
        assert!((ocean.wind_speed - 12.0).abs() < 1e-5);
        assert!(receipt.water_height_at_origin.is_some());
        assert!(receipt.sky_daylight_factor.is_some());
    }

    #[test]
    fn hydrate_and_step_krakatoa_eruption_120_ticks() {
        let (session, receipt) = assert_template_deterministic_120hz(KRAKATOA_FSCN);

        for expected in [
            "SkateWorld",
            "OceanWaveField",
            "WaterFeelSpec",
            "CelestialClock",
            "SkyAtmosphereConfig",
            "CameraRig",
        ] {
            assert!(receipt.active_subsystems.iter().any(|s| s == expected));
        }

        let skate = session.skate_world.as_ref().unwrap();
        assert_eq!(skate.tick, 120);
        assert_eq!(skate.board.stance, Stance::Goofy);
        assert!((skate.tuning.max_speed - 12.2).abs() < 1e-5);
        assert!((skate.tuning.pop_impulse - 5.6).abs() < 1e-5);
        assert_eq!(skate.rails.len(), 6);

        let ocean = session.ocean_wave_field.as_ref().unwrap();
        assert!((ocean.base_level - (-1.5)).abs() < 1e-5);
        assert!((ocean.swell_scale - 2.1).abs() < 1e-5);
        assert!(receipt.water_height_at_origin.is_some());
    }

    #[test]
    fn hydrate_and_step_atlantis_egypt_saucers_120_ticks() {
        let (session, receipt) = assert_template_deterministic_120hz(ATLANTIS_FSCN);

        for expected in [
            "SkateWorld",
            "OceanWaveField",
            "WaterFeelSpec",
            "CelestialClock",
            "SkyAtmosphereConfig",
            "CameraRig",
        ] {
            assert!(receipt.active_subsystems.iter().any(|s| s == expected));
        }

        let skate = session.skate_world.as_ref().unwrap();
        assert_eq!(skate.tick, 120);
        assert!((skate.tuning.gravity - (-8.4)).abs() < 1e-5);
        assert!((skate.tuning.grind_lock_radius - 0.42).abs() < 1e-5);
        assert_eq!(skate.rails.len(), 8);
        assert!(receipt.sky_daylight_factor.unwrap() > 0.9);
    }

    #[test]
    fn hydrate_and_step_ancient_athens_hills_120_ticks() {
        let (session, receipt) = assert_template_deterministic_120hz(ATHENS_FSCN);

        for expected in [
            "SkateWorld",
            "OceanWaveField",
            "WaterFeelSpec",
            "CelestialClock",
            "SkyAtmosphereConfig",
            "CameraRig",
        ] {
            assert!(receipt.active_subsystems.iter().any(|s| s == expected));
        }

        let skate = session.skate_world.as_ref().unwrap();
        assert_eq!(skate.tick, 120);
        assert!((skate.tuning.gravity - (-10.4)).abs() < 1e-5);
        assert!((skate.tuning.max_speed - 16.5).abs() < 1e-5);
        assert_eq!(skate.rails.len(), 6);
        assert!(receipt.sky_daylight_factor.unwrap() > 0.9);
    }

    #[test]
    fn hydrate_and_step_combat_arena_120_ticks() {
        let (session, receipt) = assert_template_deterministic_120hz(COMBAT_ARENA_FSCN);

        for expected in [
            "WorldDirector",
            "AbilitySystemComponent",
            "DuelState",
            "CameraRig",
        ] {
            assert!(
                receipt.active_subsystems.iter().any(|s| s == expected),
                "missing {expected} in {:?}",
                receipt.active_subsystems
            );
        }

        let director = session.world_director.as_ref().unwrap();
        assert_eq!(director.tick(), 120);
        assert_eq!(director.actor_count(), 5, "GiantBoss + 4 crowd enemies");
        assert!(
            !director
                .actors_in_tier(DirectorTier::Tier0FullActive)
                .is_empty(),
            "Nearby arena enemies must promote into Tier0"
        );

        let hero = session
            .combatants
            .values()
            .find(|c| c.name == "PlayerHero")
            .expect("PlayerHero hydrated");
        assert_eq!(hero.abilities.tick, 120);
        assert_eq!(hero.duel.tick, 120);
        assert_eq!(hero.abilities.granted_abilities.len(), 5);
        assert_eq!(hero.abilities.attributes.current("Health"), Some(120.0));

        let boss = session
            .combatants
            .values()
            .find(|c| c.name == "GiantBoss")
            .expect("GiantBoss hydrated");
        assert_eq!(boss.duel.boss_parts.len(), 3);
        assert_eq!(boss.duel.max_hp, 2100.0);
        assert!(boss.duel.atb.current > 0.0);
    }

    #[test]
    fn hydrate_and_step_orbital_combat_120_ticks() {
        let (session, receipt) = assert_template_deterministic_120hz(ORBITAL_COMBAT_FSCN);

        for expected in [
            "CelestialClock",
            "SkyAtmosphereConfig",
            "AbilitySystemComponent",
            "DuelState",
            "CameraRig",
        ] {
            assert!(
                receipt.active_subsystems.iter().any(|s| s == expected),
                "missing {expected} in {:?}",
                receipt.active_subsystems
            );
        }

        let mecha = session
            .combatants
            .values()
            .find(|c| c.name == "TekkamanMechaHero")
            .expect("TekkamanMechaHero hydrated");
        assert_eq!(mecha.abilities.tick, 120);
        assert_eq!(mecha.abilities.granted_abilities.len(), 6);
        assert_eq!(mecha.abilities.attributes.current("Health"), Some(180.0));

        let dobrai = session
            .combatants
            .values()
            .find(|c| c.name == "DobraiGuardianBoss")
            .expect("DobraiGuardianBoss hydrated");
        assert_eq!(dobrai.duel.max_hp, 2400.0);

        // Orbital arena is set at 23:00 solar time -> deep night (daylight_factor == 0.0).
        assert_eq!(receipt.sky_daylight_factor, Some(0.0));
    }

    #[test]
    fn hydrate_and_step_code_null_city_120_ticks() {
        let (session, receipt) = assert_template_deterministic_120hz(CODE_NULL_FSCN);

        for expected in [
            "SableSpinnerRig",
            "KiteDroneController",
            "NoirAtmosphereConfig",
            "NoirDetailRangeCuller",
            "CelestialClock",
            "SkyAtmosphereConfig",
            "CameraRig",
        ] {
            assert!(
                receipt.active_subsystems.iter().any(|s| s == expected),
                "missing {expected} in {:?}",
                receipt.active_subsystems
            );
        }

        let spinner = session.sable_spinner.as_ref().unwrap();
        assert_eq!(spinner.tick, 120);
        assert!(spinner.position.is_finite());
        assert!((spinner.feel.mass_kg - 1500.0).abs() < 1e-4);

        let drone = session.kite_drone.as_ref().unwrap();
        assert_eq!(drone.tick, 120);
        assert!(drone.position.is_finite());

        let noir = session.noir_atmosphere.as_ref().unwrap();
        assert!((noir.fog_density - 0.0024).abs() < 1e-6);
        assert!((noir.rain_intensity - 0.85).abs() < 1e-6);
        assert!((noir.wetness - 0.9).abs() < 1e-6);

        let culler = session.noir_culler.as_ref().unwrap();
        assert!(culler.tracked_count() > 0);
    }

    #[test]
    fn minimal_synthetic_fscn_knobs_wake_subsystems() {
        let fscn = r#"
[foreplay_scene name="SyntheticKnobTest" format=1]
[feel_spec key="sable.cruise_speed_mps" value=55.0]
[feel_spec key="noir.rain_intensity" value=1.2]
[feel_spec key="water.wind_speed" value=15.0]
[feel_spec key="skate.pop_impulse" value=6.8]
[feel_spec key="celestial.solar_time_hours" value=12.0]
[feel_spec key="world_director.tier0_promote_radius" value=40.0]

[node id="1:1" name="BossPartShield" type="Area3D" groups=["boss_part"]]
part_id = "shield"
part_hp = 250.0
stagger_on_break = true
"#;

        let mut session = HydratedGameSession::from_fscn_str(fscn).expect("parses");
        let receipt = session.run_headless_ticks(120);
        assert_eq!(receipt.frame_count, 120);
        assert_receipt_finite(&receipt);
        assert!(session.skate_world.is_some());
        assert!((session.skate_world.as_ref().unwrap().tuning.pop_impulse - 6.8).abs() < 1e-5);
        assert!(session.sable_spinner.is_some());
        assert!(
            (session
                .sable_spinner
                .as_ref()
                .unwrap()
                .feel
                .cruise_speed_mps
                - 55.0)
                .abs()
                < 1e-4
        );
        assert!(session.kite_drone.is_some());
        assert!(session.ocean_wave_field.is_some());
        assert!(session.noir_atmosphere.is_some());
        assert!(session.celestial_clock.is_some());
        assert!(session.world_director.is_some());
        assert_eq!(session.combatants.len(), 1);
    }

    #[test]
    fn invalid_fscn_returns_hydration_error() {
        let err = HydratedGameSession::from_fscn_str("not valid fscn syntax [[[").unwrap_err();
        assert!(matches!(err, HydrationError::Parse(_)));
    }
}
