// SPDX-License-Identifier: MPL-2.0
//! Headless Bevy `0.20.1` ECS Integration for `foreplay-ir` Curves & `foreplay-core` Subsystems (`MPL-2.0`).
//!
//! Closes the ECS scheduling gap between core runtime algorithms and `foreplay-sim` by wiring:
//! - [`SimTween`]: deterministic `foreplay_core::tween_theme::Tween` component driving entity
//!   properties and optional [`ForeplayTransform3D`].
//! - [`SimCurveFollower`]: `foreplay_ir::curves_noise::{Curve3D, PathFollow3D}` spline traversal
//!   with twist-free Bishop frames synced to [`ForeplayTransform3D`].
//! - [`SimNavCrowdAgent`] + [`SimCrowdResource`]: `foreplay_core::nav_crowd::NavCrowdManager`
//!   SoA ORCA/RVO2 crowd avoidance stepped deterministically over ECS entities.
//! - [`SimSkeletonModifiers`]: `foreplay_core::skeleton_modifiers` (`SkeletonModifierStack`,
//!   `AnimGraphNode` root motion) advancing [`Skeleton3D`] poses and optional [`ForeplayTransform3D`].
//! - [`EngineEcsWorld`] & [`SimWorld`](crate::SimWorld) fixed-update schedule integration,
//!   canonical [`SimHasher`] world digest parity, and `10,000+` ticks/sec throughput gate.

use std::collections::BTreeMap;
use std::fmt;

use bevy_ecs::bundle::Bundle;
use bevy_ecs::prelude::{
    Component, Entity, IntoScheduleConfigs, Or, Query, Res, ResMut, Resource, Schedule, SystemSet,
    With, World,
};
use bevy_math::{Quat, Vec3};
use foreplay_core::ForeplayTransform3D;
use foreplay_core::anim_tree::Skeleton3D;
use foreplay_core::animation::AnimationClip;
use foreplay_core::causal_field::{PhysTalkCommand, WorldField};
use foreplay_core::nav_crowd::{CrowdAgent, NavCrowdManager};
use foreplay_core::skeleton_modifiers::{
    AnimGraphNode, RootMotionDelta, SkeletonModifierStack, apply_root_motion_to_transform,
};
use foreplay_core::tween_theme::{Tween, TweenPauseMode, TweenStepReport, TweenValue};
use foreplay_ir::IrValue;
use foreplay_ir::curves_noise::{Curve3D, Curve3DSample, PathFollow3D};

use crate::causal_ecs::{
    CausalWorldFieldResource, hash_causal_ecs_state, register_causal_resources,
    step_causal_physics_world_system,
};
use crate::clock::SimClock;
use crate::digest::SimHasher;
use crate::direct_pipeline::CachedSystemRunner;
use crate::events::SimEventQueue;
use crate::ids::{StableEntityIndex, StableIdAllocator, StableSimId};

/// Canonical fixed-update ECS phases for [`EngineEcsWorld`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EngineEcsPhase {
    Clock,
    Tween,
    CurveFollow,
    Crowd,
    Skeleton,
    Causal,
}

/// Fixed-timestep simulation clock resource for standalone [`EngineEcsWorld`] execution.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct EngineEcsClock {
    pub tick: u64,
    pub hz: u32,
    pub dt: f64,
    pub dt_f32: f32,
    pub elapsed_secs: f64,
    pub paused: bool,
}

impl EngineEcsClock {
    #[must_use]
    pub fn new(hz: u32) -> Self {
        let clamped_hz = hz.max(1);
        let dt = 1.0 / f64::from(clamped_hz);
        Self {
            tick: 0,
            hz: clamped_hz,
            dt,
            dt_f32: dt as f32,
            elapsed_secs: 0.0,
            paused: false,
        }
    }
}

impl Default for EngineEcsClock {
    fn default() -> Self {
        Self::new(120)
    }
}

/// ECS system advancing [`EngineEcsClock`].
pub fn advance_engine_ecs_clock(mut clock: ResMut<EngineEcsClock>) {
    clock.tick = clock.tick.saturating_add(1);
    clock.elapsed_secs = (clock.tick as f64) * clock.dt;
}

#[inline]
fn resolve_step_dt(
    engine_clock: Option<&EngineEcsClock>,
    sim_clock: Option<&SimClock>,
) -> (f64, bool) {
    if let Some(c) = engine_clock {
        (c.dt, c.paused)
    } else if let Some(c) = sim_clock {
        (c.dt_secs(), false)
    } else {
        (1.0 / 120.0, false)
    }
}

// ============================================================================
// Components & Resources
// ============================================================================

/// Bevy `0.20.1` ECS component driving a [`Tween`] with local property storage and optional
/// [`ForeplayTransform3D`] synchronization.
#[derive(Component, Clone, Debug, Default, PartialEq)]
pub struct SimTween {
    pub tween: Tween,
    pub values: Vec<(String, TweenValue)>,
    pub last_report: TweenStepReport,
}

impl SimTween {
    #[must_use]
    pub fn new(tween: Tween) -> Self {
        Self {
            tween,
            values: Vec::new(),
            last_report: TweenStepReport::default(),
        }
    }

    #[must_use]
    pub fn with_value(mut self, property: impl Into<String>, value: TweenValue) -> Self {
        self.set_value(property, value);
        self
    }

    pub fn set_value(&mut self, property: impl Into<String>, value: TweenValue) {
        let name = property.into();
        if let Some(slot) = self.values.iter_mut().find(|(k, _)| *k == name) {
            slot.1 = value;
        } else {
            self.values.push((name, value));
            if !self.values.is_sorted_by(|a, b| a.0 <= b.0) {
                self.values.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            }
        }
    }

    #[must_use]
    pub fn get_value(&self, property: &str) -> Option<TweenValue> {
        self.values
            .iter()
            .find(|(k, _)| k == property)
            .map(|(_, v)| *v)
    }
}

/// Bevy `0.20.1` ECS component advancing a [`PathFollow3D`] along a [`Curve3D`].
#[derive(Component, Clone, Debug, PartialEq)]
pub struct SimCurveFollower {
    pub curve: Curve3D,
    pub follower: PathFollow3D,
    pub speed_mps: f32,
    pub active: bool,
    pub last_sample: Curve3DSample,
}

impl Default for SimCurveFollower {
    fn default() -> Self {
        Self::new(Curve3D::new(), 1.0)
    }
}

impl SimCurveFollower {
    #[must_use]
    pub fn new(curve: Curve3D, speed_mps: f32) -> Self {
        Self {
            curve,
            follower: PathFollow3D::default(),
            speed_mps,
            active: true,
            last_sample: Curve3DSample {
                position: [0.0, 0.0, 0.0],
                forward: [0.0, 0.0, -1.0],
                up: [0.0, 1.0, 0.0],
                right: [1.0, 0.0, 0.0],
                rotation_quat: [0.0, 0.0, 0.0, 1.0],
                tilt: 0.0,
            },
        }
    }

    #[must_use]
    pub fn with_follower(mut self, follower: PathFollow3D) -> Self {
        self.follower = follower;
        self
    }
}

/// Bevy `0.20.1` ECS component binding an entity's [`CrowdAgent`] to [`SimCrowdResource`].
#[derive(Component, Clone, Debug, PartialEq)]
pub struct SimNavCrowdAgent {
    pub agent: CrowdAgent,
    pub goal: Option<Vec3>,
    pub arrival_tolerance: f32,
    slot_index: Option<usize>,
}

impl SimNavCrowdAgent {
    #[must_use]
    pub fn new(agent: CrowdAgent) -> Self {
        Self {
            agent,
            goal: None,
            arrival_tolerance: 0.1,
            slot_index: None,
        }
    }

    #[must_use]
    pub fn with_goal(mut self, goal: Vec3) -> Self {
        self.goal = Some(goal);
        self
    }
}

/// Bevy `0.20.1` ECS resource wrapping [`NavCrowdManager`] with deterministic O(1) slot lookup.
#[derive(Resource, Clone, Debug, Default)]
pub struct SimCrowdResource {
    pub manager: NavCrowdManager,
    id_to_slot: BTreeMap<u64, usize>,
}

impl SimCrowdResource {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn ensure_slot(&mut self, agent: &CrowdAgent) -> (usize, bool) {
        if let Some(&slot) = self.id_to_slot.get(&agent.id)
            && self
                .manager
                .agents
                .get(slot)
                .is_some_and(|a| a.id == agent.id)
        {
            return (slot, false);
        }
        let slot = self.manager.add_agent(agent.clone());
        self.id_to_slot.insert(agent.id, slot);
        (slot, true)
    }

    fn rebalance_sorted_slots(&mut self) {
        self.manager.agents.sort_unstable_by_key(|a| a.id);
        self.id_to_slot.clear();
        for (slot, a) in self.manager.agents.iter().enumerate() {
            self.id_to_slot.insert(a.id, slot);
        }
    }
}

/// Bevy `0.20.1` ECS component evaluating [`SkeletonModifierStack`] and optional [`AnimGraphNode`] root motion.
#[derive(Component, Debug)]
pub struct SimSkeletonModifiers {
    pub skeleton: Skeleton3D,
    pub stack: SkeletonModifierStack,
    pub anim_graph: Option<AnimGraphNode>,
    pub clips: BTreeMap<String, AnimationClip>,
    pub root_node_path: String,
    pub param1d: f32,
    pub param2d: [f32; 2],
    pub playback_times: BTreeMap<String, f32>,
    pub sm_params: BTreeMap<String, IrValue>,
    pub last_root_motion: RootMotionDelta,
    pub apply_root_motion: bool,
    pub active: bool,
}

impl Default for SimSkeletonModifiers {
    fn default() -> Self {
        Self::new(Skeleton3D::new())
    }
}

impl SimSkeletonModifiers {
    #[must_use]
    pub fn new(skeleton: Skeleton3D) -> Self {
        Self {
            skeleton,
            stack: SkeletonModifierStack::new(),
            anim_graph: None,
            clips: BTreeMap::new(),
            root_node_path: "Root".to_owned(),
            param1d: 0.0,
            param2d: [0.0, 0.0],
            playback_times: BTreeMap::new(),
            sm_params: BTreeMap::new(),
            last_root_motion: RootMotionDelta::default(),
            apply_root_motion: true,
            active: true,
        }
    }
}

// ============================================================================
// Fixed-Update ECS Systems
// ============================================================================

/// Fixed-update ECS system advancing all [`SimTween`] components.
pub fn step_sim_tweens_system(
    engine_clock: Option<Res<EngineEcsClock>>,
    sim_clock: Option<Res<SimClock>>,
    mut query: Query<(&mut SimTween, Option<&mut ForeplayTransform3D>)>,
) {
    let (dt, paused) = resolve_step_dt(engine_clock.as_deref(), sim_clock.as_deref());
    for (mut sim_tween, mut xform_opt) in &mut query {
        let SimTween {
            tween,
            values,
            last_report,
        } = &mut *sim_tween;
        if !tween.is_valid() || !tween.is_running() {
            continue;
        }
        if paused && tween.pause_mode != TweenPauseMode::Process {
            continue;
        }

        tween.step_with_reader_into(
            dt,
            paused,
            |_, prop| values.iter().find(|(k, _)| k == prop).map(|(_, v)| *v),
            last_report,
        );

        let mut inserted_new = false;
        for ch in &last_report.property_changes {
            if let Some(slot) = values.iter_mut().find(|(k, _)| *k == ch.property) {
                slot.1 = ch.value;
            } else {
                values.push((ch.property.clone(), ch.value));
                inserted_new = true;
            }
            if let Some(ref mut xform) = xform_opt {
                apply_tween_to_transform(xform, &ch.property, ch.value);
            }
        }
        if inserted_new && !values.is_sorted_by(|a, b| a.0 <= b.0) {
            values.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        }
    }
}

#[inline]
fn apply_tween_to_transform(xform: &mut ForeplayTransform3D, prop: &str, value: TweenValue) {
    match (prop, value) {
        ("translation" | "position", TweenValue::Vec3(v)) => {
            xform.translation = Vec3::from_array(v);
        }
        ("rotation" | "rotation_quat", TweenValue::Quat(q)) => {
            xform.rotation_quat = Quat::from_array(q).normalize();
        }
        ("scale", TweenValue::Vec3(v)) => {
            xform.scale = Vec3::from_array(v);
        }
        ("x", TweenValue::F64(v)) => xform.translation.x = v as f32,
        ("y", TweenValue::F64(v)) => xform.translation.y = v as f32,
        ("z", TweenValue::F64(v)) => xform.translation.z = v as f32,
        _ => {}
    }
}

/// Fixed-update ECS system advancing all [`SimCurveFollower`] entities along their [`Curve3D`].
pub fn step_curve_followers_system(
    engine_clock: Option<Res<EngineEcsClock>>,
    sim_clock: Option<Res<SimClock>>,
    mut query: Query<(&mut SimCurveFollower, Option<&mut ForeplayTransform3D>)>,
) {
    let (dt, paused) = resolve_step_dt(engine_clock.as_deref(), sim_clock.as_deref());
    if paused {
        return;
    }
    let dt_f32 = dt as f32;
    for (mut follower_comp, xform_opt) in &mut query {
        if !follower_comp.active {
            continue;
        }
        let SimCurveFollower {
            curve,
            follower,
            speed_mps,
            last_sample,
            ..
        } = &mut *follower_comp;
        let sample = follower.advance(*speed_mps * dt_f32, curve);
        *last_sample = sample;
        if let Some(mut xform) = xform_opt {
            xform.translation = Vec3::from_array(sample.position);
            xform.rotation_quat = Quat::from_array(sample.rotation_quat);
        }
    }
}

/// Fixed-update ECS system synchronizing [`SimNavCrowdAgent`] entities with [`SimCrowdResource`],
/// stepping SoA ORCA crowd avoidance, and writing back updated positions/velocities.
pub fn step_nav_crowd_system(
    engine_clock: Option<Res<EngineEcsClock>>,
    sim_clock: Option<Res<SimClock>>,
    mut crowd: ResMut<SimCrowdResource>,
    mut query: Query<(&mut SimNavCrowdAgent, Option<&mut ForeplayTransform3D>)>,
) {
    let (dt, paused) = resolve_step_dt(engine_clock.as_deref(), sim_clock.as_deref());
    if paused {
        return;
    }
    let dt_f32 = (dt as f32).max(1e-5);

    // 1. Register new agents (if any) and sync ECS component inputs into `NavCrowdManager`
    let mut need_rebalance = false;
    for (mut sim_agent, _) in &mut query {
        let valid_cached = sim_agent.slot_index.is_some_and(|slot| {
            crowd
                .manager
                .agents
                .get(slot)
                .is_some_and(|a| a.id == sim_agent.agent.id)
        });
        if !valid_cached {
            let (slot, newly_added) = crowd.ensure_slot(&sim_agent.agent);
            sim_agent.slot_index = Some(slot);
            need_rebalance |= newly_added;
        }
        if let Some(goal) = sim_agent.goal {
            let to_goal = Vec3::new(
                goal.x - sim_agent.agent.position.x,
                0.0,
                goal.z - sim_agent.agent.position.z,
            );
            let dist = to_goal.length();
            let new_pref = if dist > sim_agent.arrival_tolerance.max(0.01) {
                (to_goal / dist) * sim_agent.agent.max_speed.min(dist / dt_f32)
            } else {
                Vec3::ZERO
            };
            if sim_agent.agent.preferred_velocity != new_pref {
                sim_agent.agent.preferred_velocity = new_pref;
            }
        }
        if !need_rebalance
            && let Some(slot) = sim_agent.slot_index
            && let Some(dst) = crowd.manager.agents.get_mut(slot)
            && *dst != sim_agent.agent
        {
            *dst = sim_agent.agent.clone();
        }
    }
    if need_rebalance {
        crowd.rebalance_sorted_slots();
        for (mut sim_agent, _) in &mut query {
            let new_slot = crowd.id_to_slot.get(&sim_agent.agent.id).copied();
            if sim_agent.slot_index != new_slot {
                sim_agent.slot_index = new_slot;
            }
            if let Some(slot) = new_slot
                && let Some(dst) = crowd.manager.agents.get_mut(slot)
                && *dst != sim_agent.agent
            {
                *dst = sim_agent.agent.clone();
            }
        }
    }

    if crowd.manager.agents.is_empty() {
        return;
    }

    // 3. Step SoA ORCA crowd solver (zero-alloc after warmup)
    crowd.manager.step(dt_f32);

    // 4. Write updated velocities & positions back to ECS components & transforms
    for (mut sim_agent, xform_opt) in &mut query {
        if let Some(slot) = sim_agent.slot_index
            && let Some(src) = crowd.manager.agents.get(slot)
        {
            if sim_agent.agent.position != src.position
                || sim_agent.agent.velocity != src.velocity
            {
                sim_agent.agent.position = src.position;
                sim_agent.agent.velocity = src.velocity;
            }
            if let Some(mut xform) = xform_opt
                && xform.translation != src.position
            {
                xform.translation = src.position;
            }
        }
    }
}

/// Fixed-update ECS system evaluating [`SimSkeletonModifiers`] (`AnimGraphNode` root motion +
/// [`SkeletonModifierStack`]) and syncing optional [`ForeplayTransform3D`].
pub fn step_skeleton_modifiers_system(
    engine_clock: Option<Res<EngineEcsClock>>,
    sim_clock: Option<Res<SimClock>>,
    mut query: Query<(&mut SimSkeletonModifiers, Option<&mut ForeplayTransform3D>)>,
) {
    let (dt, paused) = resolve_step_dt(engine_clock.as_deref(), sim_clock.as_deref());
    if paused {
        return;
    }
    let dt_f32 = dt as f32;
    for (mut skel_comp, mut xform_opt) in &mut query {
        if !skel_comp.active {
            continue;
        }
        let SimSkeletonModifiers {
            skeleton,
            stack,
            anim_graph,
            clips,
            root_node_path,
            param1d,
            param2d,
            playback_times,
            sm_params,
            last_root_motion,
            apply_root_motion,
            ..
        } = &mut *skel_comp;

        if let Some(graph) = anim_graph.as_mut() {
            let delta = graph.evaluate_root_motion(
                clips,
                root_node_path,
                dt_f32,
                *param1d,
                *param2d,
                playback_times,
                sm_params,
            );
            *last_root_motion = delta;
            if *apply_root_motion && let Some(ref mut xform) = xform_opt {
                apply_root_motion_to_transform(xform, delta);
            }
        }
        stack.evaluate(skeleton, dt_f32);
    }
}

// ============================================================================
// Schedule Builder, Standalone Driver & Deterministic SimHasher Digest
// ============================================================================

/// Registers all engine ECS systems onto a `bevy_ecs::Schedule` in deterministic phase order.
pub fn register_engine_ecs_systems(schedule: &mut Schedule) {
    schedule.configure_sets(
        (
            EngineEcsPhase::Clock,
            EngineEcsPhase::Tween,
            EngineEcsPhase::CurveFollow,
            EngineEcsPhase::Crowd,
            EngineEcsPhase::Skeleton,
            EngineEcsPhase::Causal,
        )
            .chain(),
    );
    schedule.add_systems(advance_engine_ecs_clock.in_set(EngineEcsPhase::Clock));
    schedule.add_systems(step_sim_tweens_system.in_set(EngineEcsPhase::Tween));
    schedule.add_systems(step_curve_followers_system.in_set(EngineEcsPhase::CurveFollow));
    schedule.add_systems(step_nav_crowd_system.in_set(EngineEcsPhase::Crowd));
    schedule.add_systems(step_skeleton_modifiers_system.in_set(EngineEcsPhase::Skeleton));
    schedule.add_systems(step_causal_physics_world_system.in_set(EngineEcsPhase::Causal));
}

/// Computes a canonical FNV-1a 64-bit world digest over engine ECS resources & components
/// using [`SimHasher`], strictly ordered independent of `bevy_ecs::Entity` slot order.
pub fn compute_engine_world_digest(world: &mut World) -> u64 {
    let mut h = SimHasher::new();

    if let Some(clock) = world.get_resource::<EngineEcsClock>() {
        h.write_u8(0xA0);
        h.write_u64(clock.tick);
        h.write_u32(clock.hz);
        h.write_bool(clock.paused);
    } else if let Some(clock) = world.get_resource::<SimClock>() {
        h.write_u8(0xA1);
        h.write_u64(clock.tick);
        h.write_u32(clock.hz);
    }

    if let Some(crowd) = world.get_resource::<SimCrowdResource>() {
        h.write_u8(0xA2);
        let mut agent_order: Vec<usize> = (0..crowd.manager.agents.len()).collect();
        agent_order.sort_unstable_by_key(|&i| crowd.manager.agents[i].id);
        h.write_u32(agent_order.len() as u32);
        for i in agent_order {
            let a = &crowd.manager.agents[i];
            h.write_u64(a.id);
            hash_vec3(&mut h, a.position);
            hash_vec3(&mut h, a.velocity);
            hash_vec3(&mut h, a.preferred_velocity);
        }
        let mut obst_order: Vec<usize> = (0..crowd.manager.obstacles.len()).collect();
        obst_order.sort_unstable_by_key(|&i| crowd.manager.obstacles[i].id);
        h.write_u32(obst_order.len() as u32);
        for i in obst_order {
            let o = &crowd.manager.obstacles[i];
            h.write_u64(o.id);
            hash_vec3(&mut h, o.position);
            hash_vec3(&mut h, o.velocity);
        }
    }

    #[allow(clippy::type_complexity)]
    let mut q = world.query_filtered::<(
        Entity,
        Option<&StableSimId>,
        Option<&ForeplayTransform3D>,
        Option<&SimTween>,
        Option<&SimCurveFollower>,
        Option<&SimNavCrowdAgent>,
        Option<&SimSkeletonModifiers>,
    ), Or<(
        With<ForeplayTransform3D>,
        With<SimTween>,
        With<SimCurveFollower>,
        With<SimNavCrowdAgent>,
        With<SimSkeletonModifiers>,
    )>>();
    let mut entities: Vec<_> = q
        .iter(world)
        .map(|(e, sid, xf, tw, cf, crowd_ag, sk)| {
            let key = if let Some(id) = sid {
                (0u8, id.0, e)
            } else if let Some(ag) = crowd_ag {
                (1u8, ag.agent.id, e)
            } else {
                (2u8, e.to_bits(), e)
            };
            (key, xf, tw, cf, crowd_ag, sk)
        })
        .collect();
    entities.sort_unstable_by_key(|(key, ..)| *key);

    h.write_u8(0xA3);
    h.write_u32(entities.len() as u32);

    for ((tag, k1, _entity), xf_opt, tw_opt, cf_opt, ag_opt, sk_opt) in entities {
        h.write_u8(tag);
        h.write_u64(k1);

        if let Some(xf) = xf_opt {
            h.write_u8(0xB0);
            hash_vec3(&mut h, xf.translation);
            hash_f32_slice(&mut h, &xf.rotation_quat.to_array());
            hash_vec3(&mut h, xf.scale);
        }

        if let Some(tw) = tw_opt {
            h.write_u8(0xB1);
            h.write_f64(tw.tween.total_elapsed_time());
            h.write_u32(tw.tween.loops_completed());
            h.write_bool(tw.tween.is_running());
            h.write_bool(tw.tween.is_valid());
            h.write_u32(tw.values.len() as u32);
            for (k, v) in &tw.values {
                h.write_bytes(k.as_bytes());
                hash_tween_value(&mut h, *v);
            }
        }

        if let Some(cf) = cf_opt {
            h.write_u8(0xB2);
            h.write_f32(cf.follower.progress);
            hash_f32_slice(&mut h, &cf.last_sample.position);
            hash_f32_slice(&mut h, &cf.last_sample.forward);
            hash_f32_slice(&mut h, &cf.last_sample.up);
            hash_f32_slice(&mut h, &cf.last_sample.rotation_quat);
        }

        if let Some(ag) = ag_opt {
            h.write_u8(0xB3);
            h.write_u64(ag.agent.id);
            hash_vec3(&mut h, ag.agent.position);
            hash_vec3(&mut h, ag.agent.velocity);
        }

        if let Some(sk) = sk_opt {
            h.write_u8(0xB4);
            h.write_u32(sk.skeleton.bones.len() as u32);
            for b in &sk.skeleton.bones {
                hash_f32_slice(&mut h, &b.pose_local.to_cols_array());
                hash_f32_slice(&mut h, &b.global_pose.to_cols_array());
            }
            hash_vec3(&mut h, sk.last_root_motion.translation);
            hash_f32_slice(&mut h, &sk.last_root_motion.rotation.to_array());
            h.write_u32(sk.playback_times.len() as u32);
            for (clip, &t) in &sk.playback_times {
                h.write_bytes(clip.as_bytes());
                h.write_f32(t);
            }
        }
    }

    hash_causal_ecs_state(world, &mut h);

    h.finish()
}

#[inline]
fn hash_f32_slice(h: &mut SimHasher, vals: &[f32]) {
    for &v in vals {
        h.write_f32(v);
    }
}

#[inline]
fn hash_vec3(h: &mut SimHasher, v: Vec3) {
    h.write_f32(v.x);
    h.write_f32(v.y);
    h.write_f32(v.z);
}

#[inline]
fn hash_tween_value(h: &mut SimHasher, v: TweenValue) {
    match v {
        TweenValue::F64(x) => {
            h.write_u8(0);
            h.write_f64(x);
        }
        TweenValue::Vec2(a) => {
            h.write_u8(1);
            hash_f32_slice(h, &a);
        }
        TweenValue::Vec3(a) => {
            h.write_u8(2);
            hash_f32_slice(h, &a);
        }
        TweenValue::Vec4(a) => {
            h.write_u8(3);
            hash_f32_slice(h, &a);
        }
        TweenValue::Quat(a) => {
            h.write_u8(4);
            hash_f32_slice(h, &a);
        }
        TweenValue::Color(a) => {
            h.write_u8(5);
            hash_f32_slice(h, &a);
        }
    }
}

#[allow(clippy::type_complexity)]
type EngineTweenParams = (
    Option<Res<'static, EngineEcsClock>>,
    Option<Res<'static, SimClock>>,
    Query<'static, 'static, (&'static mut SimTween, Option<&'static mut ForeplayTransform3D>)>,
);

#[allow(clippy::type_complexity)]
type EngineCurveParams = (
    Option<Res<'static, EngineEcsClock>>,
    Option<Res<'static, SimClock>>,
    Query<
        'static,
        'static,
        (
            &'static mut SimCurveFollower,
            Option<&'static mut ForeplayTransform3D>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type EngineCrowdParams = (
    Option<Res<'static, EngineEcsClock>>,
    Option<Res<'static, SimClock>>,
    ResMut<'static, SimCrowdResource>,
    Query<
        'static,
        'static,
        (
            &'static mut SimNavCrowdAgent,
            Option<&'static mut ForeplayTransform3D>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type EngineSkeletonParams = (
    Option<Res<'static, EngineEcsClock>>,
    Option<Res<'static, SimClock>>,
    Query<
        'static,
        'static,
        (
            &'static mut SimSkeletonModifiers,
            Option<&'static mut ForeplayTransform3D>,
        ),
    >,
);

struct EngineEcsRunners {
    tweens: CachedSystemRunner<EngineTweenParams>,
    curves: CachedSystemRunner<EngineCurveParams>,
    crowd: CachedSystemRunner<EngineCrowdParams>,
    skeleton: CachedSystemRunner<EngineSkeletonParams>,
}

impl EngineEcsRunners {
    fn new(world: &mut World) -> Self {
        Self {
            tweens: CachedSystemRunner::new(world),
            curves: CachedSystemRunner::new(world),
            crowd: CachedSystemRunner::new(world),
            skeleton: CachedSystemRunner::new(world),
        }
    }

    #[inline]
    fn step(&mut self, world: &mut World) {
        self.tweens
            .run_deferred_manual(world, |(engine_clock, sim_clock, query)| {
                step_sim_tweens_system(engine_clock, sim_clock, query);
            })
            .expect("step_sim_tweens_system params valid");
        self.curves
            .run_deferred_manual(world, |(engine_clock, sim_clock, query)| {
                step_curve_followers_system(engine_clock, sim_clock, query);
            })
            .expect("step_curve_followers_system params valid");
        self.crowd
            .run_deferred_manual(world, |(engine_clock, sim_clock, crowd, query)| {
                step_nav_crowd_system(engine_clock, sim_clock, crowd, query);
            })
            .expect("step_nav_crowd_system params valid");
        self.skeleton
            .run_deferred_manual(world, |(engine_clock, sim_clock, query)| {
                step_skeleton_modifiers_system(engine_clock, sim_clock, query);
            })
            .expect("step_skeleton_modifiers_system params valid");
    }
}

/// Standalone headless Bevy `0.20.1` ECS world driving [`SimTween`], [`SimCurveFollower`],
/// [`SimNavCrowdAgent`] / [`SimCrowdResource`], and [`SimSkeletonModifiers`].
pub struct EngineEcsWorld {
    world: World,
    runners: EngineEcsRunners,
}

impl fmt::Debug for EngineEcsWorld {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngineEcsWorld")
            .field("clock", &self.clock())
            .field("entities", &self.world.entities().len())
            .finish()
    }
}

impl Default for EngineEcsWorld {
    fn default() -> Self {
        Self::new(120)
    }
}

impl EngineEcsWorld {
    /// Construct a new headless [`EngineEcsWorld`] running at `hz` ticks/sec.
    #[must_use]
    pub fn new(hz: u32) -> Self {
        let mut world = World::new();
        world.insert_resource(EngineEcsClock::new(hz));
        world.insert_resource(StableIdAllocator::default());
        world.insert_resource(StableEntityIndex::default());
        world.insert_resource(SimCrowdResource::default());
        register_causal_resources(&mut world);

        let runners = EngineEcsRunners::new(&mut world);

        Self { world, runners }
    }

    /// Read-only access to the causal [`WorldField`] resource.
    #[must_use]
    pub fn world_field(&self) -> &WorldField {
        &self.world.resource::<CausalWorldFieldResource>().0
    }

    /// Mutable access to the causal [`WorldField`] resource.
    pub fn world_field_mut(&mut self) -> &mut WorldField {
        &mut self
            .world
            .resource_mut::<CausalWorldFieldResource>()
            .into_inner()
            .0
    }

    /// Enqueues a [`PhysTalkCommand`] intervention for the next tick.
    pub fn push_phys_talk_cmd(&mut self, cmd: PhysTalkCommand) {
        self.world
            .resource_mut::<SimEventQueue<PhysTalkCommand>>()
            .push(cmd);
    }

    #[must_use]
    pub fn clock(&self) -> EngineEcsClock {
        *self.world.resource::<EngineEcsClock>()
    }

    #[must_use]
    pub fn world(&self) -> &World {
        &self.world
    }

    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// Spawns an entity with an automatically assigned monotonic [`StableSimId`].
    pub fn spawn_sim_entity<B: Bundle>(&mut self, bundle: B) -> (StableSimId, Entity) {
        let stable_id = self.world.resource_mut::<StableIdAllocator>().alloc();
        let entity = self.world.spawn((stable_id, bundle)).id();
        self.world
            .resource_mut::<StableEntityIndex>()
            .register(stable_id, entity);
        (stable_id, entity)
    }

    /// Advance the headless ECS world by one fixed tick.
    pub fn tick(&mut self) {
        self.world.increment_change_tick();
        let next_tick = {
            let mut clock = self.world.resource_mut::<EngineEcsClock>();
            clock.tick = clock.tick.saturating_add(1);
            clock.elapsed_secs = (clock.tick as f64) * clock.dt;
            clock.tick
        };
        if (next_tick & 0xFFFF) == 0 {
            self.world.check_change_ticks();
        }
        self.runners.step(&mut self.world);
        step_causal_physics_world_system(&mut self.world);
    }

    /// Advance the headless ECS world by `count` fixed ticks.
    pub fn step_ticks(&mut self, count: u32) {
        for _ in 0..count {
            self.tick();
        }
    }

    /// Computes canonical [`SimHasher`] world digest over all active ECS state.
    pub fn digest(&mut self) -> u64 {
        compute_engine_world_digest(&mut self.world)
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;
    use std::time::Instant;

    use foreplay_core::anim_tree::{AnimationNodeAnimation, AnimationTreeNode, Bone3D};
    use foreplay_core::animation::{InterpolationMode, Keyframe, LoopMode};
    use foreplay_core::nav_crowd::NavigationObstacle3D;
    use foreplay_core::skeleton_modifiers::{
        LookAtModifier3D, SpringBoneJointConfig, SpringBoneSimulator3D, SpringChainConfig,
    };
    use foreplay_core::tween_theme::{EaseType, TransitionType};
    use foreplay_ir::curves_noise::Curve3D;

    use super::*;
    use crate::{SimConfig, SimWorld};

    fn build_sample_curve() -> Curve3D {
        let mut c = Curve3D::new();
        c.bake_interval = 0.25;
        c.add_point([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -4.0], 0.0);
        c.add_point([6.0, 1.0, -8.0], [-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], 0.2);
        c.add_point([12.0, 0.0, 0.0], [0.0, 0.0, -4.0], [0.0, 0.0, 0.0], 0.0);
        c
    }

    fn build_sample_skeleton_mods() -> SimSkeletonModifiers {
        let mut skel = Skeleton3D::new();
        skel.add_bone(
            Bone3D::new("RootBone", None)
                .with_rest(bevy_math::Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0))),
        );
        skel.add_bone(
            Bone3D::new("Head", Some(0))
                .with_rest(bevy_math::Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0))),
        );
        skel.add_bone(
            Bone3D::new("HairTip", Some(1))
                .with_rest(bevy_math::Mat4::from_translation(Vec3::new(0.0, -0.3, 0.0))),
        );

        let mut clip = AnimationClip::new("Walk", 1.0).with_loop(LoopMode::Linear);
        clip.add_track(foreplay_core::animation::AnimationTrack::Position3DTrack {
            node_path: "Root".to_owned(),
            keyframes: vec![
                Keyframe::new(0.0, [0.0, 0.0, 0.0]),
                Keyframe::new(1.0, [0.0, 0.0, 2.4]),
            ],
            interpolation: InterpolationMode::Linear,
        });

        let mut mods = SimSkeletonModifiers::new(skel);
        mods.clips.insert("Walk".to_owned(), clip);
        mods.anim_graph = Some(AnimGraphNode::Base(AnimationTreeNode::Animation(
            AnimationNodeAnimation::new("Walk"),
        )));

        let mut look = LookAtModifier3D::new("Head");
        look.target_position = Vec3::new(2.0, 1.5, 2.0);
        mods.stack.push(look);

        let mut spring = SpringBoneSimulator3D::new();
        spring.substeps = 2;
        spring.add_chain(SpringChainConfig::new(
            vec![1, 2],
            SpringBoneJointConfig::default(),
        ));
        mods.stack.push(spring);
        mods
    }

    fn build_sample_tween() -> SimTween {
        let mut tw = Tween::new();
        tw.set_loops(0);
        tw.tween_property(0, "alpha", TweenValue::F64(1.0), 1.0)
            .with_trans(TransitionType::Quad)
            .with_ease(EaseType::Out);
        tw.parallel()
            .tween_property(0, "translation", TweenValue::Vec3([4.0, 2.0, 0.0]), 1.0)
            .with_from(TweenValue::Vec3([0.0, 0.0, 0.0]));
        SimTween::new(tw).with_value("alpha", TweenValue::F64(0.0))
    }

    fn run_engine_world(reverse_spawn_order: bool) -> (u64, Vec3, Vec3, f32, Vec3) {
        let mut ecs = EngineEcsWorld::new(120);
        ecs.world_mut()
            .resource_mut::<SimCrowdResource>()
            .manager
            .add_obstacle(NavigationObstacle3D::cylinder(100, Vec3::ZERO, 0.6, 2.0));

        let tween_e;
        let curve_e;
        let skel_e;
        let mut crowd_entities = Vec::new();

        if !reverse_spawn_order {
            (_, tween_e) =
                ecs.spawn_sim_entity((build_sample_tween(), ForeplayTransform3D::default()));
            (_, curve_e) = ecs.spawn_sim_entity((
                SimCurveFollower::new(build_sample_curve(), 3.0),
                ForeplayTransform3D::default(),
            ));
            (_, skel_e) = ecs
                .spawn_sim_entity((build_sample_skeleton_mods(), ForeplayTransform3D::default()));
            for i in 0..4u64 {
                let angle = (i as f32 / 4.0) * TAU;
                let pos = Vec3::new(5.0 * angle.cos(), 0.0, 5.0 * angle.sin());
                let ag = CrowdAgent::new(i + 1, pos, 0.35, 3.0);
                let (_, e) = ecs.spawn_sim_entity((
                    SimNavCrowdAgent::new(ag).with_goal(-pos),
                    ForeplayTransform3D::from_translation(pos),
                ));
                crowd_entities.push(e);
            }
        } else {
            // Spawn in opposite order with reversed crowd IDs; StableSimId + ID-sorted crowd must keep parity
            // Note: assign same StableSimIds by spawning in matching logical order or testing crowd ID parity
            for i in (0..4u64).rev() {
                let angle = (i as f32 / 4.0) * TAU;
                let pos = Vec3::new(5.0 * angle.cos(), 0.0, 5.0 * angle.sin());
                let ag = CrowdAgent::new(i + 1, pos, 0.35, 3.0);
                let e = ecs
                    .world_mut()
                    .spawn((
                        StableSimId(4 + i),
                        SimNavCrowdAgent::new(ag).with_goal(-pos),
                        ForeplayTransform3D::from_translation(pos),
                    ))
                    .id();
                crowd_entities.push(e);
            }
            crowd_entities.reverse();
            skel_e = ecs
                .world_mut()
                .spawn((
                    StableSimId(3),
                    build_sample_skeleton_mods(),
                    ForeplayTransform3D::default(),
                ))
                .id();
            curve_e = ecs
                .world_mut()
                .spawn((
                    StableSimId(2),
                    SimCurveFollower::new(build_sample_curve(), 3.0),
                    ForeplayTransform3D::default(),
                ))
                .id();
            tween_e = ecs
                .world_mut()
                .spawn((
                    StableSimId(1),
                    build_sample_tween(),
                    ForeplayTransform3D::default(),
                ))
                .id();
        }

        ecs.step_ticks(240);
        let digest = ecs.digest();
        let tw_pos = ecs
            .world()
            .get::<ForeplayTransform3D>(tween_e)
            .unwrap()
            .translation;
        let cf_pos = ecs
            .world()
            .get::<ForeplayTransform3D>(curve_e)
            .unwrap()
            .translation;
        let sk_z = ecs
            .world()
            .get::<ForeplayTransform3D>(skel_e)
            .unwrap()
            .translation
            .z;
        let ag0_pos = ecs
            .world()
            .get::<SimNavCrowdAgent>(crowd_entities[0])
            .unwrap()
            .agent
            .position;
        (digest, tw_pos, cf_pos, sk_z, ag0_pos)
    }

    #[test]
    fn engine_ecs_deterministic_sim_hasher_digest_parity() {
        let (digest_a, tw_a, cf_a, sk_a, ag_a) = run_engine_world(false);
        let (digest_b, tw_b, cf_b, sk_b, ag_b) = run_engine_world(true);

        assert_eq!(
            digest_a, digest_b,
            "SimHasher world digest must be invariant to ECS spawn order"
        );
        assert!(tw_a.distance(tw_b) < 1e-6 && tw_a.x > 0.0);
        assert!(cf_a.distance(cf_b) < 1e-6 && cf_a.length() > 1.0);
        assert!((sk_a - sk_b).abs() < 1e-6 && sk_a > 1.0);
        assert!(ag_a.distance(ag_b) < 1e-6 && ag_a.x < 4.5);
    }

    #[test]
    fn engine_ecs_systems_execute_inside_sim_world_schedule() {
        let mut world = SimWorld::new(SimConfig::default());
        let tween_id =
            world.spawn_sim_entity((build_sample_tween(), ForeplayTransform3D::default()));
        let curve_id = world.spawn_sim_entity((
            SimCurveFollower::new(build_sample_curve(), 4.0),
            ForeplayTransform3D::default(),
        ));
        let ag = CrowdAgent::new(1, Vec3::new(-4.0, 0.0, 0.0), 0.35, 3.0);
        let crowd_id = world.spawn_sim_entity((
            SimNavCrowdAgent::new(ag).with_goal(Vec3::new(4.0, 0.0, 0.0)),
            ForeplayTransform3D::from_translation(Vec3::new(-4.0, 0.0, 0.0)),
        ));
        let skel_id =
            world.spawn_sim_entity((build_sample_skeleton_mods(), ForeplayTransform3D::default()));

        world.step_n(120);

        let tw_ent = world.entity_of(tween_id).unwrap();
        let cf_ent = world.entity_of(curve_id).unwrap();
        let cr_ent = world.entity_of(crowd_id).unwrap();
        let sk_ent = world.entity_of(skel_id).unwrap();

        assert!(
            world
                .world()
                .get::<ForeplayTransform3D>(tw_ent)
                .unwrap()
                .translation
                .x
                > 3.9
        );
        assert!(
            world
                .world()
                .get::<ForeplayTransform3D>(cf_ent)
                .unwrap()
                .translation
                .length()
                > 1.0
        );
        assert!(
            world
                .world()
                .get::<SimNavCrowdAgent>(cr_ent)
                .unwrap()
                .agent
                .position
                .x
                > -2.0
        );
        assert!(
            world
                .world()
                .get::<ForeplayTransform3D>(sk_ent)
                .unwrap()
                .translation
                .z
                > 2.0
        );
    }

    #[test]
    fn engine_ecs_exceeds_10000_ticks_per_second() {
        let mut ecs = EngineEcsWorld::new(120);
        ecs.world_mut()
            .resource_mut::<SimCrowdResource>()
            .manager
            .add_obstacle(NavigationObstacle3D::cylinder(99, Vec3::ZERO, 0.5, 2.0));

        ecs.spawn_sim_entity((build_sample_tween(), ForeplayTransform3D::default()));
        ecs.spawn_sim_entity((
            SimCurveFollower::new(build_sample_curve(), 3.0),
            ForeplayTransform3D::default(),
        ));
        ecs.spawn_sim_entity((build_sample_skeleton_mods(), ForeplayTransform3D::default()));
        for i in 0..4u64 {
            let angle = (i as f32 / 4.0) * TAU;
            let pos = Vec3::new(6.0 * angle.cos(), 0.0, 6.0 * angle.sin());
            let ag = CrowdAgent::new(i + 1, pos, 0.35, 3.0);
            ecs.spawn_sim_entity((
                SimNavCrowdAgent::new(ag).with_goal(-pos),
                ForeplayTransform3D::from_translation(pos),
            ));
        }

        // Warmup so Curve3D LUT + NavCrowdManager SoA scratch + SpringBone scratch stabilize
        ecs.step_ticks(200);

        let ticks = 10_000_u32;
        let start = Instant::now();
        ecs.step_ticks(ticks);
        let elapsed = start.elapsed();
        let secs = elapsed.as_secs_f64().max(1e-9);
        let tps = (ticks as f64) / secs;
        let digest = ecs.digest();

        println!(
            "engine_ecs benchmark: {ticks} ticks in {:.3}s => {:.1} ticks/s ({:.2} us/tick), digest=0x{digest:016x}",
            secs,
            tps,
            (secs * 1_000_000.0) / f64::from(ticks)
        );
        assert!(
            tps >= 10_000.0,
            "expected >= 10,000 ticks/sec, measured {tps:.1} ticks/sec ({elapsed:?})"
        );
    }
}
