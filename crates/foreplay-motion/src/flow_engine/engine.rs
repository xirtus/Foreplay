// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-alloc [`FlowEngine`]: prioritized multi-layer composition (`Base`, `Overlay`,
//! `Additive`, `Reflex`), momentum-conserving [`SpringInertializer`] domain swaps,
//! [`TransitionEnvelope`] handoff, automatic [`EventSink`] merging, and [`choice::Senses`] bridge.

use crate::choice::{Move, Senses};
use crate::flow_engine::aux_bridge::{ContactHysteresis, apply_aux_to_pose_frame};
use crate::flow_engine::bus::{EventSink, FlowBus, StyleVector};
use crate::flow_engine::flat_mlp::{
    FPINST04_IN, FPINST04_POSE_OUT, FlatMlp, Fpinst04Model, FpinstModel, MlpScratch,
    PhaseContactAux, eval_pose_and_aux_common,
};
use crate::flow_engine::layer::blend_pose_masked;
use crate::flow_engine::pose::{
    ContactFlags, LayerMask, MAX_JOINTS, PhaseState, PoseFrame, quat_log, vec_exp,
};
use crate::flow_engine::transition::{FlowSource, FlowTransition, LayerTier, SpringInertializer};
use crate::instinct::SkeletonJointMap;
use bevy_math::{Mat3, Quat, Vec3};
use std::f32::consts::LN_2;

/// Maximum simultaneous prioritized layer tiers (`Base`, `Overlay`, `Additive`, `Reflex`).
pub const MAX_LAYERS: usize = 4;

/// Momentum-carrying pose snapshot handed across domain/source boundaries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransitionEnvelope {
    pub hips: Vec3,
    pub hips_vel: Vec3,
    pub rot: [Quat; MAX_JOINTS],
    pub ang_vel: [Vec3; MAX_JOINTS],
    pub contact: ContactFlags,
    pub phase: PhaseState,
    pub world_pos: Vec3,
    pub world_yaw: f32,
}

impl Default for TransitionEnvelope {
    fn default() -> Self {
        Self {
            hips: Vec3::ZERO,
            hips_vel: Vec3::ZERO,
            rot: [Quat::IDENTITY; MAX_JOINTS],
            ang_vel: [Vec3::ZERO; MAX_JOINTS],
            contact: ContactFlags::NONE,
            phase: PhaseState::default(),
            world_pos: Vec3::ZERO,
            world_yaw: 0.0,
        }
    }
}

impl TransitionEnvelope {
    /// Capture a [`TransitionEnvelope`] from the current displayed [`PoseFrame`].
    #[inline]
    #[must_use]
    pub fn from_pose(pose: &PoseFrame) -> Self {
        Self {
            hips: pose.hips,
            hips_vel: pose.hips_vel,
            rot: pose.rot,
            ang_vel: pose.ang_vel,
            contact: pose.contact,
            phase: pose.phase,
            world_pos: pose.world_pos,
            world_yaw: pose.world_yaw,
        }
    }

    /// Reconstruct a [`PoseFrame`] carrying this envelope's kinematics.
    #[inline]
    #[must_use]
    pub fn to_pose(&self, joint_count: usize) -> PoseFrame {
        let mut pose = PoseFrame::new(joint_count);
        pose.hips = self.hips;
        pose.hips_vel = self.hips_vel;
        pose.rot = self.rot;
        pose.ang_vel = self.ang_vel;
        pose.contact = self.contact;
        pose.phase = self.phase;
        pose.world_pos = self.world_pos;
        pose.world_yaw = self.world_yaw;
        pose
    }
}

/// Bridge [`choice::Senses`] into a fresh [`FlowBus`].
#[must_use]
pub fn from_choice_senses(senses: &Senses) -> FlowBus {
    let mut bus = FlowBus::default();
    apply_choice_senses(&mut bus, senses);
    bus
}

/// Update an existing [`FlowBus`] in place from [`choice::Senses`], preserving
/// world probes, prosody, body dimensions, and locomotion wish.
pub fn apply_choice_senses(bus: &mut FlowBus, senses: &Senses) {
    bus.danger = senses.danger;
    bus.afloat = senses.afloat;
    bus.down = senses.down;
    bus.airborne = matches!(senses.wish, Move::Fall) && !senses.down && !senses.afloat;
    if senses.danger || matches!(senses.wish, Move::Fight) {
        bus.style.martial_tension = bus.style.martial_tension.max(0.8);
    }
    if senses.danger {
        bus.style.fear = bus.style.fear.max(0.5);
    }
    if matches!(senses.wish, Move::Dance | Move::Play) {
        bus.style.joy = bus.style.joy.max(0.4);
    }
}

/// Recommended [`FlowTransition`] timing when switching between two high-level [`Move`] domains.
#[must_use]
pub fn transition_for_move(from: Move, to: Move, urgent: bool) -> FlowTransition {
    if urgent || matches!(to, Move::Fall | Move::Fight) {
        FlowTransition {
            halflife_root: 0.08,
            halflife_limbs: 0.05,
            preserve_phase: false,
            preserve_momentum: true,
        }
    } else if matches!(to, Move::Swim | Move::Play) {
        FlowTransition {
            halflife_root: 0.13,
            halflife_limbs: 0.08,
            preserve_phase: matches!(from, Move::Walk | Move::Swim | Move::Play),
            preserve_momentum: true,
        }
    } else if matches!(to, Move::Dance | Move::Use) {
        FlowTransition {
            halflife_root: 0.16,
            halflife_limbs: 0.11,
            preserve_phase: matches!(from, Move::Walk | Move::Dance),
            preserve_momentum: true,
        }
    } else {
        FlowTransition::default()
    }
}

struct LayerSlot {
    source: Box<dyn FlowSource>,
    weight: f32,
    target_weight: f32,
    fade_halflife: f32,
    mask_override: Option<LayerMask>,
}

#[derive(Clone, Copy)]
struct PendingTransition {
    src: PoseFrame,
    config: FlowTransition,
}

/// Borrowed layer input for 100% stack-only [`FlowEngine::step_borrowed`] execution.
pub struct BorrowedLayer<'a> {
    pub source: &'a mut dyn FlowSource,
    pub weight: f32,
    pub mask_override: Option<LayerMask>,
}

/// Zero-alloc runtime composer for Instinct FLOW.
///
/// Manages up to 4 prioritized layer tiers (`Base`, `Overlay`, `Additive`, `Reflex`),
/// inertializes `Base` swaps with [`SpringInertializer`] while conserving linear and
/// angular momentum (with 1-frame back-projection for $C^1$ continuity on the swap tick),
/// merges per-layer [`EventSink`]s without heap allocations, and exposes
/// [`TransitionEnvelope`] snapshots.
pub struct FlowEngine {
    slots: [Option<LayerSlot>; MAX_LAYERS],
    inertializer: SpringInertializer,
    pending_transition: Option<PendingTransition>,
    last_base_pose: PoseFrame,
    last_pose: PoseFrame,
    phase_offset: f32,
    has_stepped: bool,
    // Pre-allocated inline scratch buffers: zero heap allocation inside step().
    scratch_base: PoseFrame,
    scratch_layer: PoseFrame,
    scratch_blend: PoseFrame,
    scratch_events: EventSink,
}

impl Default for FlowEngine {
    fn default() -> Self {
        Self::new(0)
    }
}

impl FlowEngine {
    /// Create a new [`FlowEngine`] pre-sized for `default_joints` (stack-allocated up to [`MAX_JOINTS`]).
    #[must_use]
    pub fn new(default_joints: usize) -> Self {
        Self {
            slots: [None, None, None, None],
            inertializer: SpringInertializer::default(),
            pending_transition: None,
            last_base_pose: PoseFrame::new(default_joints),
            last_pose: PoseFrame::new(default_joints),
            phase_offset: 0.0,
            has_stepped: false,
            scratch_base: PoseFrame::new(default_joints),
            scratch_layer: PoseFrame::new(default_joints),
            scratch_blend: PoseFrame::new(default_joints),
            scratch_events: EventSink::new(),
        }
    }

    /// Bridge [`choice::Senses`] into a fresh [`FlowBus`].
    #[inline]
    #[must_use]
    pub fn from_choice_senses(senses: &Senses) -> FlowBus {
        from_choice_senses(senses)
    }

    /// Install or replace a layer in the slot matching `source.tier()`.
    ///
    /// Replacing an active `LayerTier::Base` source automatically arms a
    /// momentum-conserving [`SpringInertializer`] transition using `FlowTransition::default()`.
    /// Returns any displaced source without allocating.
    pub fn set_layer(&mut self, source: Box<dyn FlowSource>) -> Option<Box<dyn FlowSource>> {
        let tier = source.tier();
        if tier == LayerTier::Base {
            return self.swap_base(source, FlowTransition::default());
        }
        let idx = tier as usize;
        let prev = self.slots[idx].replace(LayerSlot {
            source,
            weight: 1.0,
            target_weight: 1.0,
            fade_halflife: 0.0,
            mask_override: None,
        });
        prev.map(|s| s.source)
    }

    /// Swap the `LayerTier::Base` source with explicit [`FlowTransition`] settings.
    ///
    /// If the engine has already stepped at least once, captures the last base-only
    /// pose and velocities so unchanged higher-priority layers are not applied twice
    /// when the next [`Self::step`] inertializes across the domain boundary.
    pub fn swap_base(
        &mut self,
        new_base: Box<dyn FlowSource>,
        config: FlowTransition,
    ) -> Option<Box<dyn FlowSource>> {
        if self.has_stepped {
            self.pending_transition = Some(PendingTransition { src: self.last_base_pose, config });
        }
        let prev = self.slots[LayerTier::Base as usize].replace(LayerSlot {
            source: new_base,
            weight: 1.0,
            target_weight: 1.0,
            fade_halflife: 0.0,
            mask_override: None,
        });
        prev.map(|s| s.source)
    }

    /// Swap the `LayerTier::Base` source using an external [`TransitionEnvelope`]
    /// (for example, one emitted by [`crate::choice::Chooser::step_with_envelope`]).
    pub fn swap_base_with_envelope(
        &mut self,
        new_base: Box<dyn FlowSource>,
        envelope: &TransitionEnvelope,
        joint_count: usize,
        config: FlowTransition,
    ) -> Option<Box<dyn FlowSource>> {
        self.pending_transition =
            Some(PendingTransition { src: envelope.to_pose(joint_count), config });
        let prev = self.slots[LayerTier::Base as usize].replace(LayerSlot {
            source: new_base,
            weight: 1.0,
            target_weight: 1.0,
            fade_halflife: 0.0,
            mask_override: None,
        });
        prev.map(|s| s.source)
    }

    /// Arm a spring-inertialized transition on the next step (useful with [`Self::step_borrowed`]).
    #[inline]
    pub fn arm_transition(&mut self, config: FlowTransition) {
        if self.has_stepped {
            self.pending_transition = Some(PendingTransition { src: self.last_base_pose, config });
        }
    }

    /// Arm a transition explicitly from an external [`TransitionEnvelope`].
    #[inline]
    pub fn arm_transition_from_envelope(
        &mut self,
        envelope: &TransitionEnvelope,
        joint_count: usize,
        config: FlowTransition,
    ) {
        self.pending_transition =
            Some(PendingTransition { src: envelope.to_pose(joint_count), config });
    }

    /// Remove and return the layer in `tier`, if any.
    pub fn clear_layer(&mut self, tier: LayerTier) -> Option<Box<dyn FlowSource>> {
        self.slots[tier as usize].take().map(|s| s.source)
    }

    /// Set the immediate blend weight (`0.0..=1.0`) for `tier` (no fade).
    #[inline]
    pub fn set_layer_weight(&mut self, tier: LayerTier, weight: f32) {
        if let Some(slot) = &mut self.slots[tier as usize] {
            let w = weight.clamp(0.0, 1.0);
            slot.weight = w;
            slot.target_weight = w;
            slot.fade_halflife = 0.0;
        }
    }

    /// Smoothly fade `tier` toward `target_weight` with exponential `halflife` (seconds).
    #[inline]
    pub fn fade_layer_weight(&mut self, tier: LayerTier, target_weight: f32, halflife: f32) {
        if let Some(slot) = &mut self.slots[tier as usize] {
            slot.target_weight = target_weight.clamp(0.0, 1.0);
            slot.fade_halflife = halflife.max(0.0);
            if slot.fade_halflife <= 1e-5 {
                slot.weight = slot.target_weight;
            }
        }
    }

    /// Override the [`LayerMask`] of an installed tier (`None` restores `source.mask()`).
    #[inline]
    pub fn set_layer_mask(&mut self, tier: LayerTier, mask: Option<LayerMask>) {
        if let Some(slot) = &mut self.slots[tier as usize] {
            slot.mask_override = mask;
        }
    }

    /// Current blend weight of `tier` (`0.0` if empty).
    #[inline]
    #[must_use]
    pub fn layer_weight(&self, tier: LayerTier) -> f32 {
        self.slots[tier as usize].as_ref().map_or(0.0, |s| s.weight)
    }

    /// Number of currently occupied layer slots (`0..=4`).
    #[inline]
    #[must_use]
    pub fn active_layer_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Capture the current [`TransitionEnvelope`] from the last stepped pose.
    #[inline]
    #[must_use]
    pub fn envelope(&self) -> TransitionEnvelope {
        TransitionEnvelope::from_pose(&self.last_pose)
    }

    /// Read-only access to the active [`SpringInertializer`] (for convergence diagnostics).
    #[inline]
    #[must_use]
    pub fn inertializer(&self) -> &SpringInertializer {
        &self.inertializer
    }

    /// Last displayed [`PoseFrame`].
    #[inline]
    #[must_use]
    pub fn last_pose(&self) -> &PoseFrame {
        &self.last_pose
    }

    /// Reset inertializer state and history.
    pub fn reset(&mut self) {
        self.inertializer.reset();
        self.pending_transition = None;
        self.phase_offset = 0.0;
        self.has_stepped = false;
    }

    /// Advance all active owned layers by `dt`, apply momentum-conserving inertialization
    /// on base swaps, compose prioritized tiers (`Base -> Overlay -> Additive -> Reflex`),
    /// and merge all emitted [`EventSink`]s. Performs **zero heap allocations**.
    pub fn step(&mut self, bus: &FlowBus, dt: f32, out: &mut PoseFrame, events: &mut EventSink) {
        events.clear();
        let safe_dt = dt.max(0.0);

        // 1. Evaluate Base tier (index 0).
        let has_base = if let Some(base_slot) = &mut self.slots[LayerTier::Base as usize] {
            self.scratch_events.clear();
            self.scratch_base.joint_count = out.joint_count.max(self.last_base_pose.joint_count);
            base_slot.source.evaluate(bus, safe_dt, &mut self.scratch_base, &mut self.scratch_events);
            merge_events(&self.scratch_events, events);
            true
        } else {
            self.scratch_base = self.last_base_pose;
            false
        };

        // 2. Apply pending or active SpringInertializer to Base pose and keep base-only history.
        self.apply_base_inertializer(safe_dt, has_base);
        self.last_base_pose = self.scratch_base;

        // 3. Compose higher-priority tiers in strict order: Overlay -> Additive -> Reflex.
        let current_in_base = self.compose_higher_tiers(bus, safe_dt, events);
        let final_pose = if current_in_base { &self.scratch_base } else { &self.scratch_blend };
        *out = *final_pose;
        self.last_pose = *final_pose;
        self.has_stepped = true;
    }

    /// Zero-allocation live `FPINST04` evaluation composing
    /// [`Fpinst04Model::eval_pose_and_aux`] -> safe ortho6d decode into `out.rot`
    /// (bounded by `out.count()` via `joint_map`) -> [`apply_aux_to_pose_frame`]
    /// (chatter-filtered [`ContactHysteresis`] + unit-norm [`PhaseState`]).
    ///
    /// Preserves non-foot bits on `out.contact`, caller-supplied root/hips
    /// fields, and unmapped joints. Returns `(aux, foot_locks)` where
    /// `foot_locks` is `[left, right]` ready for [`crate::ik::FootLocks::solve`].
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn eval_fpinst04_into(
        model: &Fpinst04Model,
        input: &[f32; FPINST04_IN],
        style: &StyleVector,
        freq_hz: f32,
        joint_map: &SkeletonJointMap,
        scratch: &mut MlpScratch,
        hysteresis: &mut ContactHysteresis,
        out: &mut PoseFrame,
    ) -> (PhaseContactAux, [bool; 2]) {
        Self::eval_fpinst_mlp_into(
            model.mlp(),
            input,
            style,
            freq_hz,
            joint_map,
            scratch,
            hysteresis,
            out,
        )
    }

    /// Zero-allocation live `FPINST04..08` / `FPINST5H..8H` evaluation taking a
    /// slice `input` of length `>= model.input_dim()`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn eval_fpinst_into(
        model: &FpinstModel,
        input: &[f32],
        style: &StyleVector,
        freq_hz: f32,
        joint_map: &SkeletonJointMap,
        scratch: &mut MlpScratch,
        hysteresis: &mut ContactHysteresis,
        out: &mut PoseFrame,
    ) -> (PhaseContactAux, [bool; 2]) {
        Self::eval_fpinst_mlp_into(
            model.mlp(),
            input,
            style,
            freq_hz,
            joint_map,
            scratch,
            hysteresis,
            out,
        )
    }

    #[inline]
    fn foot_locks_from_frame(frame: &PoseFrame) -> [bool; 2] {
        [
            frame.contact.contains(ContactFlags::LEFT_FOOT),
            frame.contact.contains(ContactFlags::RIGHT_FOOT),
        ]
    }

    #[inline]
    fn apply_pose_and_aux_into(
        pose: &[f32; FPINST04_POSE_OUT],
        aux: &PhaseContactAux,
        freq_hz: f32,
        joint_map: &SkeletonJointMap,
        hysteresis: &mut ContactHysteresis,
        out: &mut PoseFrame,
    ) {
        let limit = out.count();
        for (k, slot) in joint_map.joints.iter().enumerate() {
            if let Some(j) = *slot
                && j < limit
            {
                out.rot[j] = decode_ortho6d_safe(&pose[k * 6..k * 6 + 6]);
            }
        }
        apply_aux_to_pose_frame(hysteresis, aux, freq_hz, out);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_fpinst_mlp_into(
        mlp: &FlatMlp,
        input: &[f32],
        style: &StyleVector,
        freq_hz: f32,
        joint_map: &SkeletonJointMap,
        scratch: &mut MlpScratch,
        hysteresis: &mut ContactHysteresis,
        out: &mut PoseFrame,
    ) -> (PhaseContactAux, [bool; 2]) {
        let (pose, aux) = eval_pose_and_aux_common(mlp, input, style, scratch);
        Self::apply_pose_and_aux_into(&pose, &aux, freq_hz, joint_map, hysteresis, out);
        (aux, Self::foot_locks_from_frame(out))
    }

    /// Zero-allocation live `FPINST04` step on [`FlowEngine`], keeping
    /// [`Self::step`] and [`Self::step_borrowed`] completely unchanged.
    ///
    /// Caller supplies root/hips kinematics, non-foot contact flags, anchors,
    /// and active `joint_count` inside `out`. Composes:
    /// 1. [`Self::eval_fpinst04_into`] (`Fpinst04Model::eval_pose_and_aux` ->
    ///    safe ortho6d decode -> [`apply_aux_to_pose_frame`] + [`ContactHysteresis`]).
    /// 2. Steady-state angular-velocity finite difference for mapped joints
    ///    (skipped across active/pending transitions; caller `hips_vel` preserved).
    /// 3. Pending/active [`SpringInertializer`] and [`preserve_contact_phase`].
    /// 4. Higher-priority `Overlay -> Additive -> Reflex` slots and event merging.
    ///
    /// Returns `(aux, foot_locks)` with `foot_locks` synchronized to the final
    /// `out.contact` foot bits for [`crate::ik::FootLocks::solve`].
    #[allow(clippy::too_many_arguments)]
    pub fn step_fpinst04_aux(
        &mut self,
        model: &Fpinst04Model,
        input: &[f32; FPINST04_IN],
        style: &StyleVector,
        freq_hz: f32,
        dt: f32,
        joint_map: &SkeletonJointMap,
        scratch: &mut MlpScratch,
        hysteresis: &mut ContactHysteresis,
        bus: &FlowBus,
        out: &mut PoseFrame,
        events: &mut EventSink,
    ) -> (PhaseContactAux, [bool; 2]) {
        self.step_fpinst_mlp_aux(
            model.mlp(),
            input,
            style,
            freq_hz,
            dt,
            joint_map,
            scratch,
            hysteresis,
            bus,
            out,
            events,
        )
    }

    /// Zero-allocation live `FPINST04..08` / `FPINST5H..8H` step on [`FlowEngine`]
    /// taking a slice `input` of length `>= model.input_dim()`, leaving
    /// [`Self::step_fpinst04_aux`] unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn step_fpinst_aux(
        &mut self,
        model: &FpinstModel,
        input: &[f32],
        style: &StyleVector,
        freq_hz: f32,
        dt: f32,
        joint_map: &SkeletonJointMap,
        scratch: &mut MlpScratch,
        hysteresis: &mut ContactHysteresis,
        bus: &FlowBus,
        out: &mut PoseFrame,
        events: &mut EventSink,
    ) -> (PhaseContactAux, [bool; 2]) {
        self.step_fpinst_mlp_aux(
            model.mlp(),
            input,
            style,
            freq_hz,
            dt,
            joint_map,
            scratch,
            hysteresis,
            bus,
            out,
            events,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_fpinst_mlp_aux(
        &mut self,
        mlp: &FlatMlp,
        input: &[f32],
        style: &StyleVector,
        freq_hz: f32,
        dt: f32,
        joint_map: &SkeletonJointMap,
        scratch: &mut MlpScratch,
        hysteresis: &mut ContactHysteresis,
        bus: &FlowBus,
        out: &mut PoseFrame,
        events: &mut EventSink,
    ) -> (PhaseContactAux, [bool; 2]) {
        let (pose, aux) = eval_pose_and_aux_common(mlp, input, style, scratch);
        self.step_fpinst_pose_aux_into(
            &pose, aux, freq_hz, dt, joint_map, hysteresis, bus, out, events,
        )
    }

    /// Zero-allocation [`FlowEngine`] step consuming a pre-evaluated fused pose
    /// (`132`-dim ortho6d) and [`PhaseContactAux`] prediction (used by both
    /// single-model and ensemble runners with a single shared code path).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_fpinst_pose_aux_into(
        &mut self,
        pose: &[f32; FPINST04_POSE_OUT],
        aux: PhaseContactAux,
        freq_hz: f32,
        dt: f32,
        joint_map: &SkeletonJointMap,
        hysteresis: &mut ContactHysteresis,
        bus: &FlowBus,
        out: &mut PoseFrame,
        events: &mut EventSink,
    ) -> (PhaseContactAux, [bool; 2]) {
        events.clear();
        let safe_dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        let prev_base = self.last_base_pose;
        self.scratch_base = *out;

        // Pre-compose foot flags are updated inside `self.scratch_base.contact`;
        // final `foot_locks` are read after inertializer and higher-tier composition.
        Self::apply_pose_and_aux_into(
            pose,
            &aux,
            freq_hz,
            joint_map,
            hysteresis,
            &mut self.scratch_base,
        );

        // Track finite-difference angular velocities on neural-driven joints in
        // steady state so a later swap_base inherits real momentum without
        // clobbering caller hips_vel or spiking across a swap tick. During
        // pending/active transitions, clear mapped ang_vel before applying the
        // spring so reusing `out` does not accumulate velocity corrections.
        if self.pending_transition.is_some()
            || (self.inertializer.active_joints > 0 && safe_dt > 0.0)
        {
            let limit = self.scratch_base.count();
            for slot in &joint_map.joints {
                if let Some(j) = *slot
                    && j < limit
                {
                    self.scratch_base.ang_vel[j] = Vec3::ZERO;
                }
            }
        } else if self.has_stepped && self.inertializer.active_joints == 0 && safe_dt > 1e-6 {
            let inv_dt = 1.0 / safe_dt;
            let limit = self.scratch_base.count().min(prev_base.count());
            for slot in &joint_map.joints {
                if let Some(j) = *slot
                    && j < limit
                {
                    let w = quat_log(self.scratch_base.rot[j] * prev_base.rot[j].inverse()) * inv_dt;
                    if w.is_finite() {
                        self.scratch_base.ang_vel[j] = w;
                    }
                }
            }
        }

        self.apply_base_inertializer(safe_dt, true);
        self.last_base_pose = self.scratch_base;

        let current_in_base = self.compose_higher_tiers(bus, safe_dt, events);
        let final_pose = if current_in_base { &self.scratch_base } else { &self.scratch_blend };
        *out = *final_pose;
        self.last_pose = *final_pose;
        self.has_stepped = true;

        (aux, Self::foot_locks_from_frame(final_pose))
    }

    fn compose_higher_tiers(&mut self, bus: &FlowBus, safe_dt: f32, events: &mut EventSink) -> bool {
        let mut current_in_base = true;
        for tier in [LayerTier::Overlay, LayerTier::Additive, LayerTier::Reflex] {
            let idx = tier as usize;
            let Some(slot) = &mut self.slots[idx] else {
                continue;
            };
            advance_fade(slot, safe_dt);
            if slot.weight <= 1e-6 {
                continue;
            }
            let (base_ref, out_mut) = if current_in_base {
                (&self.scratch_base, &mut self.scratch_blend)
            } else {
                (&self.scratch_blend, &mut self.scratch_base)
            };

            self.scratch_layer.joint_count = base_ref.joint_count;
            self.scratch_events.clear();
            slot.source.evaluate(bus, safe_dt, &mut self.scratch_layer, &mut self.scratch_events);
            merge_events(&self.scratch_events, events);

            let raw_mask = slot.mask_override.unwrap_or_else(|| slot.source.mask());
            let mask = if slot.weight >= 1.0 - 1e-6 { raw_mask } else { raw_mask.scaled(slot.weight) };
            let additive = tier == LayerTier::Additive;
            blend_pose_masked(base_ref, &self.scratch_layer, &mask, additive, out_mut);
            current_in_base = !current_in_base;
        }
        current_in_base
    }

    /// 100% stack-only step accepting borrowed layers (indexed by `LayerTier as usize`).
    /// Never touches the heap, even during setup or domain swaps.
    pub fn step_borrowed(
        &mut self,
        mut layers: [Option<BorrowedLayer<'_>>; MAX_LAYERS],
        bus: &FlowBus,
        dt: f32,
        out: &mut PoseFrame,
        events: &mut EventSink,
    ) {
        events.clear();
        let safe_dt = dt.max(0.0);

        let has_base = if let Some(base) = &mut layers[LayerTier::Base as usize] {
            self.scratch_events.clear();
            self.scratch_base.joint_count = out.joint_count.max(self.last_base_pose.joint_count);
            base.source.evaluate(bus, safe_dt, &mut self.scratch_base, &mut self.scratch_events);
            merge_events(&self.scratch_events, events);
            true
        } else {
            self.scratch_base = self.last_base_pose;
            false
        };

        self.apply_base_inertializer(safe_dt, has_base);
        self.last_base_pose = self.scratch_base;

        let mut current_in_base = true;
        for tier in [LayerTier::Overlay, LayerTier::Additive, LayerTier::Reflex] {
            let Some(layer) = &mut layers[tier as usize] else {
                continue;
            };
            let w = layer.weight.clamp(0.0, 1.0);
            if w <= 1e-6 {
                continue;
            }
            let (base_ref, out_mut) = if current_in_base {
                (&self.scratch_base, &mut self.scratch_blend)
            } else {
                (&self.scratch_blend, &mut self.scratch_base)
            };

            self.scratch_layer.joint_count = base_ref.joint_count;
            self.scratch_events.clear();
            layer.source.evaluate(bus, safe_dt, &mut self.scratch_layer, &mut self.scratch_events);
            merge_events(&self.scratch_events, events);

            let raw_mask = layer.mask_override.unwrap_or_else(|| layer.source.mask());
            let mask = if w >= 1.0 - 1e-6 { raw_mask } else { raw_mask.scaled(w) };
            let additive = tier == LayerTier::Additive;
            blend_pose_masked(base_ref, &self.scratch_layer, &mask, additive, out_mut);
            current_in_base = !current_in_base;
        }

        let final_pose = if current_in_base { &self.scratch_base } else { &self.scratch_blend };
        *out = *final_pose;
        self.last_pose = *final_pose;
        self.has_stepped = true;
    }

    fn apply_base_inertializer(&mut self, dt: f32, has_base: bool) {
        if let Some(pending) = self.pending_transition.take() {
            self.inertializer.config = pending.config;
            if pending.config.preserve_phase {
                self.phase_offset =
                    preserve_contact_phase(&pending.src.phase, &mut self.scratch_base.phase, dt);
            } else {
                self.phase_offset = 0.0;
            }
            // Back-project the new base pose by `dt` to match `pending.src`'s timestamp
            // so the spring decay step yields exact C1 velocity continuity on the swap tick.
            let mut dst_prev = self.scratch_base;
            if dt > 1e-6 && pending.config.preserve_momentum {
                let n = dst_prev.count();
                dst_prev.hips -= dst_prev.hips_vel * dt;
                for j in 0..n {
                    dst_prev.rot[j] = (vec_exp(-dst_prev.ang_vel[j] * dt) * dst_prev.rot[j]).normalize();
                }
            }
            self.inertializer.transition(&pending.src, &dst_prev);
        } else if has_base && self.phase_offset != 0.0 {
            self.scratch_base.phase.cycle =
                (self.scratch_base.phase.cycle + self.phase_offset).rem_euclid(1.0);
        }
        if self.inertializer.active_joints > 0 && dt > 0.0 {
            self.inertializer.apply(&mut self.scratch_base, dt);
        }
    }
}

#[inline]
fn advance_fade(slot: &mut LayerSlot, dt: f32) {
    if (slot.weight - slot.target_weight).abs() <= 1e-5 {
        slot.weight = slot.target_weight;
        return;
    }
    if slot.fade_halflife <= 1e-5 || dt <= 0.0 {
        slot.weight = slot.target_weight;
        return;
    }
    let alpha = 1.0 - (-LN_2 * dt / slot.fade_halflife).exp();
    slot.weight += (slot.target_weight - slot.weight) * alpha;
    if (slot.weight - slot.target_weight).abs() <= 1e-4 {
        slot.weight = slot.target_weight;
    }
}

#[inline]
fn merge_events(src: &EventSink, dst: &mut EventSink) {
    let len = src.len as usize;
    for i in 0..len {
        if let Some(ev) = src.events[i]
            && !dst.push(ev)
        {
            break;
        }
    }
}

/// Decode a 6D rotation representation into a finite unit [`Quat`].
/// Matches [`crate::instinct::turn`] on well-conditioned vectors while guarding
/// against NaN/Inf, overflow, zero-norm, and collinear degenerate inputs.
#[inline]
fn decode_ortho6d_safe(v: &[f32]) -> Quat {
    if v.len() < 6 || !v[..6].iter().all(|x| x.is_finite()) {
        return Quat::IDENTITY;
    }
    let a = Vec3::new(v[0], v[1], v[2]).try_normalize().unwrap_or(Vec3::X);
    let b = Vec3::new(v[3], v[4], v[5]).try_normalize().unwrap_or(Vec3::Y);
    let c = a.cross(b).try_normalize().unwrap_or_else(|| a.any_orthonormal_vector());
    let q = Quat::from_mat3(&Mat3::from_cols(a, c.cross(a), c));
    if q.is_finite() && q.length_squared() > 1e-6 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Align `dst.cycle` with `src.cycle` advanced by `dt` and return the persistent offset
/// (`(target - raw_dst_cycle).rem_euclid(1.0)`) so subsequent evaluations keep phase continuity.
#[inline]
fn preserve_contact_phase(src: &PhaseState, dst: &mut PhaseState, dt: f32) -> f32 {
    let raw_cycle = dst.cycle;
    let freq = if dst.freq_hz > 1e-4 { dst.freq_hz } else { src.freq_hz };
    let target = if freq > 1e-4 {
        dst.freq_hz = freq;
        (src.cycle + freq * dt).rem_euclid(1.0)
    } else {
        src.cycle
    };
    dst.cycle = target;
    // Preserve non-zero DeepPhase manifold channels if the destination hasn't populated them.
    let dst_energy: f32 = dst.manifold.iter().map(|c| c[0] * c[0] + c[1] * c[1]).sum();
    if dst_energy < 1e-6 {
        dst.manifold = src.manifold;
    }
    (target - raw_cycle).rem_euclid(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow_engine::bus::FlowEvent;
    use crate::flow_engine::layer::{head_neck, own_joints, spine_only, upper_body};
    use crate::flow_engine::pose::{ContactPoint, quat_log};
    use crate::own;
    use crate::skeleton::Globals;
    use std::f32::consts::TAU;

    /// Smooth continuous test source with analytical velocities and foot anchors.
    struct AnalyticSource {
        tier: LayerTier,
        mask: LayerMask,
        time: f32,
        freq_hz: f32,
        amp_rad: f32,
        hips_y: f32,
        hips_z_vel: f32,
        emit_event: Option<FlowEvent>,
        joints: usize,
    }

    impl AnalyticSource {
        fn base(joints: usize, freq_hz: f32, amp_rad: f32, hips_y: f32, hips_z_vel: f32) -> Self {
            Self {
                tier: LayerTier::Base,
                mask: LayerMask::FULL,
                time: 0.0,
                freq_hz,
                amp_rad,
                hips_y,
                hips_z_vel,
                emit_event: None,
                joints,
            }
        }
    }

    impl FlowSource for AnalyticSource {
        fn tier(&self) -> LayerTier {
            self.tier
        }

        fn mask(&self) -> LayerMask {
            self.mask
        }

        fn evaluate(&mut self, _bus: &FlowBus, dt: f32, out: &mut PoseFrame, events: &mut EventSink) {
            self.time += dt;
            let w = TAU * self.freq_hz;
            let phase = self.time * w;
            out.joint_count = self.joints as u8;
            out.world_pos = Vec3::new(0.0, 0.0, self.hips_z_vel * self.time);
            out.world_yaw = 0.0;
            out.hips = Vec3::new(0.0, self.hips_y + 0.03 * phase.sin(), 0.0);
            out.hips_vel = Vec3::new(0.0, 0.03 * w * phase.cos(), self.hips_z_vel);
            out.phase = PhaseState {
                cycle: (self.time * self.freq_hz).rem_euclid(1.0),
                freq_hz: self.freq_hz,
                manifold: [[phase.cos(), phase.sin()]; 5],
            };
            out.contact = ContactFlags::LEFT_FOOT;
            out.foot_anchors[0] = ContactPoint::at(Vec3::new(0.1, 0.0, 0.0), Vec3::Y, 1.0);
            out.foot_anchors[1] = ContactPoint::default();

            for j in 0..self.joints {
                let offset = j as f32 * 0.25;
                let angle = self.amp_rad * (phase + offset).sin();
                let omega = self.amp_rad * w * (phase + offset).cos();
                out.rot[j] = Quat::from_rotation_x(angle);
                out.ang_vel[j] = Vec3::new(omega, 0.0, 0.0);
            }
            if let Some(ev) = self.emit_event {
                events.push(ev);
            }
        }
    }

    #[test]
    fn cross_domain_switch_preserves_velocity_without_pop() {
        let sk = own::skeleton();
        let dt = 1.0 / 60.0;
        let bus = FlowBus::default();
        let mut engine = FlowEngine::new(sk.len());

        // Start in Walk-like domain A.
        let src_a = AnalyticSource::base(sk.len(), 1.2, 0.55, 0.94, 1.5);
        engine.set_layer(Box::new(src_a));

        let mut pose = PoseFrame::new(sk.len());
        let mut events = EventSink::new();
        for _ in 0..20 {
            engine.step(&bus, dt, &mut pose, &mut events);
        }
        let pre_swap_pose = pose;

        // Swap to a sharply different Ski-like domain B (different height, phase, amplitude).
        let mut src_b = AnalyticSource::base(sk.len(), 0.7, -0.85, 0.72, 5.0);
        src_b.time = 0.63;
        engine.swap_base(Box::new(src_b), FlowTransition::default());

        // Evaluate the exact swap tick.
        engine.step(&bus, dt, &mut pose, &mut events);

        // Verify C1 angular-velocity continuity on the swap tick across all 28 joints!
        for j in 0..sk.len() {
            let realized_omega = quat_log(pose.rot[j] * pre_swap_pose.rot[j].inverse()) / dt;
            let expected_omega = pre_swap_pose.ang_vel[j];
            let diff = (realized_omega - expected_omega).length();
            // Spring damping accelerates gently over dt, but there must be zero discontinuity pop.
            assert!(
                diff < 4.0,
                "joint {j} velocity pop too high: realized={realized_omega:?}, expected={expected_omega:?}, diff={diff}"
            );
        }

        // Verify hips height didn't teleport on the swap tick (0.94 -> 0.72 would be 22 cm raw!).
        let hips_jump = (pose.hips.y - pre_swap_pose.hips.y).abs();
        assert!(hips_jump < 0.025, "hips teleported by {hips_jump} m on swap tick");

        // Verify contact phase continuity when preserve_phase is enabled.
        let expected_phase = (pre_swap_pose.phase.cycle + 0.7 * dt).rem_euclid(1.0);
        assert!((pose.phase.cycle - expected_phase).abs() < 1e-4);
    }

    #[test]
    fn masked_upper_body_overlay_has_zero_lower_body_drift_or_skate() {
        let sk = own::skeleton();
        let dt = 1.0 / 60.0;
        let bus = FlowBus::default();

        // Reference engine: Base only.
        let mut ref_engine = FlowEngine::new(sk.len());
        ref_engine.set_layer(Box::new(AnalyticSource::base(sk.len(), 1.0, 0.4, 0.94, 1.4)));

        // Layered engine: identical Base + aggressive upper-body Overlay.
        let mut layered = FlowEngine::new(sk.len());
        layered.set_layer(Box::new(AnalyticSource::base(sk.len(), 1.0, 0.4, 0.94, 1.4)));
        let mut overlay = AnalyticSource::base(sk.len(), 3.0, 1.2, 2.0, 9.0);
        overlay.tier = LayerTier::Overlay;
        overlay.mask = upper_body(&sk);
        overlay.emit_event = Some(FlowEvent::StrikeImpact {
            hand_or_foot: 1,
            world_pos: Vec3::new(0.5, 1.4, 0.6),
            impulse_ns: 120.0,
        });
        layered.set_layer(Box::new(overlay));

        let mut ref_pose = PoseFrame::new(sk.len());
        let mut lay_pose = PoseFrame::new(sk.len());
        let mut ref_ev = EventSink::new();
        let mut lay_ev = EventSink::new();
        let mut fk_ref = Globals::default();
        let mut fk_lay = Globals::default();

        for step in 0..60 {
            // Toggle overlay abruptly every 10 frames!
            layered.set_layer_weight(LayerTier::Overlay, if (step / 10) % 2 == 0 { 1.0 } else { 0.0 });
            ref_engine.step(&bus, dt, &mut ref_pose, &mut ref_ev);
            layered.step(&bus, dt, &mut lay_pose, &mut lay_ev);

            // Foot anchors must be bit-exact identical.
            assert_eq!(lay_pose.foot_anchors, ref_pose.foot_anchors);
            assert_eq!(lay_pose.hips, ref_pose.hips);

            // Full FK check on both feet: 0.0 mm drift!
            sk.fk(ref_pose.hips, &ref_pose.rot[..sk.len()], &mut fk_ref);
            sk.fk(lay_pose.hips, &lay_pose.rot[..sk.len()], &mut fk_lay);
            let l_err = fk_lay.pos[own_joints::LEFT_FOOT].distance(fk_ref.pos[own_joints::LEFT_FOOT]);
            let r_err = fk_lay.pos[own_joints::RIGHT_FOOT].distance(fk_ref.pos[own_joints::RIGHT_FOOT]);
            assert!(l_err < 1e-6, "left foot drifted {l_err} m at step {step}");
            assert!(r_err < 1e-6, "right foot drifted {r_err} m at step {step}");

            // Confirm overlay actually moved upper body when active and merged its event.
            if (step / 10) % 2 == 0 {
                assert!(lay_ev.len >= 1);
                let hand_diff = fk_lay.pos[own_joints::LEFT_HAND].distance(fk_ref.pos[own_joints::LEFT_HAND]);
                assert!(hand_diff > 0.01 || step == 0);
            }
        }
    }

    #[test]
    fn reflex_tier_overrides_overlay_and_additive_and_merges_events() {
        let sk = own::skeleton();
        let dt = 1.0 / 60.0;
        let bus = FlowBus::default();
        let mut engine = FlowEngine::new(sk.len());

        struct ConstSource {
            tier: LayerTier,
            mask: LayerMask,
            q: Quat,
            ev: FlowEvent,
        }
        impl FlowSource for ConstSource {
            fn tier(&self) -> LayerTier {
                self.tier
            }
            fn mask(&self) -> LayerMask {
                self.mask
            }
            fn evaluate(&mut self, _b: &FlowBus, _dt: f32, out: &mut PoseFrame, events: &mut EventSink) {
                out.joint_count = own_joints::COUNT as u8;
                out.rot = [self.q; MAX_JOINTS];
                events.push(self.ev);
            }
        }

        let q_base = Quat::from_rotation_y(0.1);
        let q_over = Quat::from_rotation_y(0.6);
        let q_add = Quat::from_rotation_x(0.2);
        let q_reflex = Quat::from_rotation_z(-0.9);

        engine.set_layer(Box::new(ConstSource {
            tier: LayerTier::Base,
            mask: LayerMask::FULL,
            q: q_base,
            ev: FlowEvent::Footstep { foot: 0, world_pos: Vec3::ZERO, speed: 1.0 },
        }));
        engine.set_layer(Box::new(ConstSource {
            tier: LayerTier::Overlay,
            mask: upper_body(&sk),
            q: q_over,
            ev: FlowEvent::EdgeSpray { edge: 0, world_pos: Vec3::ZERO, intensity: 0.5 },
        }));
        engine.set_layer(Box::new(ConstSource {
            tier: LayerTier::Additive,
            mask: spine_only(&sk),
            q: q_add,
            ev: FlowEvent::StrikeImpact { hand_or_foot: 0, world_pos: Vec3::ZERO, impulse_ns: 10.0 },
        }));
        engine.set_layer(Box::new(ConstSource {
            tier: LayerTier::Reflex,
            mask: head_neck(&sk),
            q: q_reflex,
            ev: FlowEvent::CraterShockwave {
                world_pos: Vec3::ZERO,
                normal: Vec3::Y,
                impulse_ns: 500.0,
                radius_m: 3.0,
            },
        }));

        let mut pose = PoseFrame::new(sk.len());
        let mut events = EventSink::new();
        engine.step(&bus, dt, &mut pose, &mut events);

        // All 4 layer events merged automatically.
        assert_eq!(events.len, 4);
        // Legs keep Base.
        assert!(pose.rot[own_joints::LEFT_LEG].dot(q_base).abs() > 0.9999);
        // Arms take Overlay.
        assert!(pose.rot[own_joints::LEFT_ARM].dot(q_over).abs() > 0.9999);
        // Spine has Overlay + Additive delta.
        let expected_spine = (q_add * q_over).normalize();
        assert!(pose.rot[own_joints::CHEST].dot(expected_spine).abs() > 0.9999);
        // Head/neck overridden by highest-priority Reflex.
        assert!(pose.rot[own_joints::HEAD].dot(q_reflex).abs() > 0.9999);
    }

    #[test]
    fn spring_inertializer_converges_monotonically_to_target() {
        let sk = own::skeleton();
        let dt = 1.0 / 60.0;
        let bus = FlowBus::default();
        let mut engine = FlowEngine::new(sk.len());

        let mut src_a = AnalyticSource::base(sk.len(), 0.0, 0.0, 0.94, 0.0);
        src_a.amp_rad = 0.0;
        engine.set_layer(Box::new(src_a));
        let mut pose = PoseFrame::new(sk.len());
        let mut events = EventSink::new();
        engine.step(&bus, dt, &mut pose, &mut events);

        // Swap to a constant rotated target 1.0 rad away.
        struct StaticPose(Quat, Vec3);
        impl FlowSource for StaticPose {
            fn tier(&self) -> LayerTier {
                LayerTier::Base
            }
            fn evaluate(&mut self, _b: &FlowBus, _dt: f32, out: &mut PoseFrame, _e: &mut EventSink) {
                out.joint_count = own_joints::COUNT as u8;
                out.hips = self.1;
                out.rot = [self.0; MAX_JOINTS];
                out.ang_vel = [Vec3::ZERO; MAX_JOINTS];
            }
        }

        let target_q = Quat::from_rotation_x(1.0);
        let target_hips = Vec3::new(0.0, 0.60, 0.0);
        engine.swap_base(Box::new(StaticPose(target_q, target_hips)), FlowTransition::default());

        let mut prev_err = f32::MAX;
        for step in 0..90 {
            engine.step(&bus, dt, &mut pose, &mut events);
            let err = engine.inertializer().max_offset_rad();
            assert!(err <= prev_err + 1e-5, "non-monotonic convergence at step {step}: {err} > {prev_err}");
            prev_err = err;
        }
        // After 1.5 s (~10+ halflives), residual offset must be negligible and cleared.
        assert_eq!(engine.inertializer().active_joints, 0);
        assert!(engine.inertializer().max_offset_rad() < 1e-3);
        assert!(pose.hips.distance(target_hips) < 1e-3);
    }

    #[test]
    fn choice_senses_bridge_maps_flags_and_affect() {
        let senses = Senses { wish: Move::Fight, afloat: false, down: false, danger: true };
        let bus = FlowEngine::from_choice_senses(&senses);
        assert!(bus.danger);
        assert!(!bus.afloat);
        assert!(!bus.down);
        assert!(bus.style.martial_tension >= 0.8);
        assert!(bus.style.fear >= 0.5);

        let airborne = Senses { wish: Move::Fall, afloat: false, down: false, danger: false };
        assert!(from_choice_senses(&airborne).airborne);
    }

    #[test]
    fn base_swap_does_not_double_count_additive_layer() {
        let sk = own::skeleton();
        let dt = 1.0 / 60.0;
        let bus = FlowBus::default();
        let mut engine = FlowEngine::new(sk.len());

        struct StaticTier {
            tier: LayerTier,
            mask: LayerMask,
            q: Quat,
        }
        impl FlowSource for StaticTier {
            fn tier(&self) -> LayerTier {
                self.tier
            }
            fn mask(&self) -> LayerMask {
                self.mask
            }
            fn evaluate(&mut self, _b: &FlowBus, _dt: f32, out: &mut PoseFrame, _e: &mut EventSink) {
                out.joint_count = own_joints::COUNT as u8;
                out.rot = [self.q; MAX_JOINTS];
                out.ang_vel = [Vec3::ZERO; MAX_JOINTS];
            }
        }

        let q_base = Quat::from_rotation_y(0.15);
        let q_add = Quat::from_rotation_x(0.35);
        let expected_chest = (q_add * q_base).normalize();

        engine.set_layer(Box::new(StaticTier {
            tier: LayerTier::Base,
            mask: LayerMask::FULL,
            q: q_base,
        }));
        engine.set_layer(Box::new(StaticTier {
            tier: LayerTier::Additive,
            mask: spine_only(&sk),
            q: q_add,
        }));

        let mut pose = PoseFrame::new(sk.len());
        let mut events = EventSink::new();
        engine.step(&bus, dt, &mut pose, &mut events);
        assert!(pose.rot[own_joints::CHEST].dot(expected_chest).abs() > 0.9999);

        // Swap to an identical Base while Additive remains active: must not double-apply q_add.
        engine.swap_base(
            Box::new(StaticTier {
                tier: LayerTier::Base,
                mask: LayerMask::FULL,
                q: q_base,
            }),
            FlowTransition::default(),
        );
        for step in 0..10 {
            engine.step(&bus, dt, &mut pose, &mut events);
            assert!(
                pose.rot[own_joints::CHEST].dot(expected_chest).abs() > 0.9999,
                "additive double-applied on step {step}: {:?} vs {:?}",
                pose.rot[own_joints::CHEST],
                expected_chest
            );
        }

        // Clearing Base must hold base-only history without stacking Additive each frame.
        engine.clear_layer(LayerTier::Base);
        for step in 0..5 {
            engine.step(&bus, dt, &mut pose, &mut events);
            assert!(
                pose.rot[own_joints::CHEST].dot(expected_chest).abs() > 0.9999,
                "additive accumulated without Base on step {step}"
            );
        }
    }

    #[test]
    fn preserve_phase_offset_persists_across_subsequent_ticks_and_clears() {
        let sk = own::skeleton();
        let dt = 1.0 / 60.0;
        let bus = FlowBus::default();
        let mut engine = FlowEngine::new(sk.len());

        let mut src_a = AnalyticSource::base(sk.len(), 1.0, 0.2, 0.94, 1.0);
        src_a.time = 0.8 - dt;
        engine.set_layer(Box::new(src_a));

        let mut pose = PoseFrame::new(sk.len());
        let mut events = EventSink::new();
        engine.step(&bus, dt, &mut pose, &mut events);
        assert!((pose.phase.cycle - 0.8).abs() < 1e-4, "initial cycle={}", pose.phase.cycle);

        // Swap to a 1 Hz source starting at cycle 0.2 with preserve_phase=true.
        let mut src_b = AnalyticSource::base(sk.len(), 1.0, 0.2, 0.94, 1.0);
        src_b.time = 0.2;
        engine.swap_base(
            Box::new(src_b),
            FlowTransition { preserve_phase: true, ..FlowTransition::default() },
        );

        let cyclic_err = |a: f32, b: f32| {
            let d = (a - b).rem_euclid(1.0);
            d.min(1.0 - d)
        };
        for tick in 1..=6 {
            engine.step(&bus, dt, &mut pose, &mut events);
            let want = (0.8 + tick as f32 * dt).rem_euclid(1.0);
            assert!(
                cyclic_err(pose.phase.cycle, want) < 1e-4,
                "tick {tick}: got cycle {} want {want}",
                pose.phase.cycle
            );
        }

        // Chaining a second preserve_phase swap maintains continuity without double-offsetting.
        let mut src_c = AnalyticSource::base(sk.len(), 1.0, 0.2, 0.94, 1.0);
        src_c.time = 0.05;
        engine.swap_base(
            Box::new(src_c),
            FlowTransition { preserve_phase: true, ..FlowTransition::default() },
        );
        for tick in 7..=10 {
            engine.step(&bus, dt, &mut pose, &mut events);
            let want = (0.8 + tick as f32 * dt).rem_euclid(1.0);
            assert!(
                cyclic_err(pose.phase.cycle, want) < 1e-4,
                "chained tick {tick}: got cycle {} want {want}",
                pose.phase.cycle
            );
        }

        // Swapping with preserve_phase=false clears the offset and exposes raw source phase.
        let mut src_d = AnalyticSource::base(sk.len(), 1.0, 0.2, 0.94, 1.0);
        src_d.time = 0.35 - dt;
        engine.swap_base(
            Box::new(src_d),
            FlowTransition { preserve_phase: false, ..FlowTransition::default() },
        );
        engine.step(&bus, dt, &mut pose, &mut events);
        assert!(
            cyclic_err(pose.phase.cycle, 0.35) < 1e-4,
            "preserve_phase=false did not clear offset: got {}",
            pose.phase.cycle
        );
    }

    fn build_synthetic_fpinst04_bytes(hidden: usize, aux_biases: [f32; 4]) -> Vec<u8> {
        use crate::flow_engine::flat_mlp::{
            FPINST04_FUSED_OUT, FPINST04_MAGIC, FPINST04_POSE_OUT, FPINST04_VERSION,
        };
        let sizes = [FPINST04_IN, hidden, FPINST04_FUSED_OUT];
        let mut buf = Vec::new();
        buf.extend_from_slice(FPINST04_MAGIC);
        buf.extend_from_slice(&FPINST04_VERSION.to_le_bytes());
        buf.extend_from_slice(&0b10u32.to_le_bytes()); // FLAG_PHASE_CONTACT_AUX only
        buf.extend_from_slice(&(sizes.len() as u32).to_le_bytes());
        for d in sizes {
            buf.extend_from_slice(&(d as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(FPINST04_POSE_OUT as u32).to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&144u32.to_le_bytes()); // tile_pad_out aligned to 16
        let sources = b"synthetic-unit-test";
        buf.extend_from_slice(&(sources.len() as u32).to_le_bytes());
        buf.extend_from_slice(sources);
        let meta = br#"{"phase_contact_aux":true}"#;
        buf.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        buf.extend_from_slice(meta);

        // mean = 0, scale = 1
        for _ in 0..FPINST04_IN {
            buf.extend_from_slice(&0.0f32.to_le_bytes());
        }
        for _ in 0..FPINST04_IN {
            buf.extend_from_slice(&1.0f32.to_le_bytes());
        }
        // Layer 0: hidden x in weights, biases
        for r in 0..hidden {
            for k in 0..FPINST04_IN {
                let w = if r == k { 0.25f32 } else { 0.01f32 * (((r + k) % 5) as f32 - 2.0) };
                buf.extend_from_slice(&w.to_le_bytes());
            }
        }
        for _ in 0..hidden {
            buf.extend_from_slice(&0.0f32.to_le_bytes());
        }
        // Layer 1: fused_out x hidden weights, biases
        for r in 0..FPINST04_FUSED_OUT {
            for k in 0..hidden {
                let w = if r < FPINST04_POSE_OUT && k == (r % hidden) {
                    0.05f32
                } else {
                    0.0f32
                };
                buf.extend_from_slice(&w.to_le_bytes());
            }
        }
        for j in 0..22 {
            // Valid identity ortho6d basis [1, 0, 0, 0, 1, 0] per joint
            let _ = j;
            for v in [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0] {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        for b in aux_biases {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        buf
    }

    #[test]
    fn decode_ortho6d_safe_matches_turn_and_guards_degenerates() {
        let q_ref = Quat::from_euler(bevy_math::EulerRot::YXZ, 0.4, -0.25, 0.15);
        let v = crate::instinct::axes(q_ref);
        let q_safe = decode_ortho6d_safe(&v);
        let q_turn = crate::instinct::turn(&v);
        assert!(q_safe.dot(q_turn).abs() > 0.999_999);
        assert!((q_safe.length() - 1.0).abs() < 1e-6);

        let degenerates: &[&[f32]] = &[
            &[],
            &[f32::NAN, 0.0, 0.0, 0.0, 1.0, 0.0],
            &[0.0, f32::INFINITY, 0.0, 0.0, 1.0, 0.0],
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0, 0.0, 2.0], // collinear along +Z
            &[0.0, 0.0, -1.0, 0.0, 0.0, -1.0], // collinear along -Z
            &[1e30, 0.0, 0.0, 0.0, 1e30, 0.0], // overflow on length_squared
        ];
        for bad in degenerates {
            let q = decode_ortho6d_safe(bad);
            assert!(q.is_finite(), "non-finite quat for {bad:?}");
            assert!((q.length() - 1.0).abs() < 1e-5, "non-unit quat for {bad:?}: {q:?}");
        }
    }

    #[test]
    fn step_fpinst04_aux_composes_hysteresis_phase_and_overlay() {
        let sk = own::skeleton();
        let joint_map = SkeletonJointMap::build(&sk);
        let bytes = build_synthetic_fpinst04_bytes(16, [0.0, 1.0, 3.0, -3.0]);
        let model = Fpinst04Model::from_bytes(&bytes).expect("synthetic FPINST04");
        let mut scratch = MlpScratch::new();
        let mut hyst = ContactHysteresis::default();
        let mut engine = FlowEngine::new(sk.len());
        let bus = FlowBus::default();
        let dt = 1.0 / 60.0;

        // Seed an earlier Base source at cycle 0.6 so preserve_phase=true must carry it forward.
        let mut src_a = AnalyticSource::base(sk.len(), 1.5, 0.25, 0.94, 1.2);
        src_a.time = 0.4 - dt;
        engine.set_layer(Box::new(src_a));
        let mut pose = PoseFrame::new(sk.len());
        let mut events = EventSink::new();
        engine.step(&bus, dt, &mut pose, &mut events);
        let prev_cycle = pose.phase.cycle;

        // Install upper-body Overlay that emits an event; lower body & hips_vel must be preserved.
        let mut overlay = AnalyticSource::base(sk.len(), 2.0, 0.8, 1.8, 9.0);
        overlay.tier = LayerTier::Overlay;
        overlay.mask = upper_body(&sk);
        overlay.emit_event = Some(FlowEvent::StrikeImpact {
            hand_or_foot: 1,
            world_pos: Vec3::ZERO,
            impulse_ns: 42.0,
        });
        engine.set_layer(Box::new(overlay));

        engine.arm_transition(FlowTransition { preserve_phase: true, ..FlowTransition::default() });
        pose = PoseFrame::new(sk.len());
        pose.hips = Vec3::new(0.0, 0.94, 0.0);
        pose.hips_vel = Vec3::new(0.0, 0.0, 1.2);
        pose.contact = ContactFlags(ContactFlags::LEFT_HAND.0 | ContactFlags::PELVIS_SEAT.0);

        let inp = [0.1f32; FPINST04_IN];
        let style = StyleVector::default();
        let (aux, locks) = FlowEngine::step_fpinst04_aux(
            &mut engine,
            &model,
            &inp,
            &style,
            1.5,
            dt,
            &joint_map,
            &mut scratch,
            &mut hyst,
            &bus,
            &mut pose,
            &mut events,
        );

        let r = aux.sin_phase.hypot(aux.cos_phase);
        assert!((r - 1.0).abs() < 1e-5, "phase norm {r}");
        assert_eq!(locks, [true, false]);
        assert!(pose.contact.contains(ContactFlags::LEFT_FOOT));
        assert!(!pose.contact.contains(ContactFlags::RIGHT_FOOT));
        assert!(pose.contact.contains(ContactFlags::LEFT_HAND));
        assert!(pose.contact.contains(ContactFlags::PELVIS_SEAT));
        assert_eq!(events.len, 1);

        let want_cycle = (prev_cycle + 1.5 * dt).rem_euclid(1.0);
        let d = (pose.phase.cycle - want_cycle).rem_euclid(1.0);
        assert!(d.min(1.0 - d) < 1e-4, "cycle {} vs want {want_cycle}", pose.phase.cycle);

        // Steady-state frame with NaN dt must stay finite and keep caller hips_vel untouched.
        let sentinel_hips_vel = Vec3::new(0.25, 0.0, 1.2);
        pose.hips_vel = sentinel_hips_vel;
        let (_, locks2) = engine.step_fpinst04_aux(
            &model,
            &inp,
            &style,
            f32::NAN,
            f32::NAN,
            &joint_map,
            &mut scratch,
            &mut hyst,
            &bus,
            &mut pose,
            &mut events,
        );
        assert_eq!(locks2, [true, false]);
        assert_eq!(pose.hips_vel, sentinel_hips_vel);
        assert!(pose.phase.cycle.is_finite() && pose.phase.freq_hz == 0.0);
        assert!(pose.rot[..sk.len()].iter().all(|q| q.is_finite() && (q.length() - 1.0).abs() < 1e-5));
    }

    #[test]
    fn step_fpinst04_aux_resumes_ang_vel_after_settle_and_avoids_out_accumulation() {
        let sk = own::skeleton();
        let joint_map = SkeletonJointMap::build(&sk);
        let bytes = build_synthetic_fpinst04_bytes(16, [0.0, 1.0, 3.0, -3.0]);
        let model = Fpinst04Model::from_bytes(&bytes).expect("synthetic FPINST04");
        let mut scratch = MlpScratch::new();
        let mut hyst = ContactHysteresis::default();
        let mut engine = FlowEngine::new(sk.len());
        let bus = FlowBus::default();
        let mut events = EventSink::new();
        let dt = 1.0 / 60.0;
        let style = StyleVector::default();

        // Pick a mapped joint whose rotation varies cleanly with input[0].
        let tracked_j = joint_map.joints[0].expect("mapped root/hips joint");
        let make_input = |t: f32| {
            let mut inp = [0.0f32; FPINST04_IN];
            inp[0] = (t * 2.0).sin() * 2.0;
            inp[1] = (t * 2.0).cos() * 2.0;
            inp[2] = (t * 2.0).sin() * 2.0;
            inp
        };

        // 1. Warm up in steady state while reusing `pose` (`out`), matching live callers.
        let mut pose = PoseFrame::new(sk.len());
        pose.hips = Vec3::new(0.0, 0.94, 0.0);
        let mut prev_rot = pose.rot;
        for step in 0..10 {
            if step == 9 {
                prev_rot = pose.rot;
            }
            let inp = make_input(step as f32 * dt);
            engine.step_fpinst04_aux(
                &model,
                &inp,
                &style,
                1.4,
                dt,
                &joint_map,
                &mut scratch,
                &mut hyst,
                &bus,
                &mut pose,
                &mut events,
            );
        }
        let steady_w = quat_log(pose.rot[tracked_j] * prev_rot[tracked_j].inverse()) / dt;
        assert!(steady_w.length() > 1e-3, "expected moving joint before transition, got {steady_w:?}");
        assert!(
            (pose.ang_vel[tracked_j] - steady_w).length() < 1e-3,
            "steady-state ang_vel mismatch: got {:?} vs {steady_w:?}",
            pose.ang_vel[tracked_j]
        );

        // 2. Trigger a transition from an envelope carrying a strong positive angular velocity
        //    and negative offset so the critically damped spring drives positive `ov` over multiple
        //    frames (accumulating past +4 rad/s to ~+36 rad/s if `out` is not cleared).
        let mut env = TransitionEnvelope::from_pose(&pose);
        env.rot[tracked_j] = (Quat::from_rotation_z(-0.6) * pose.rot[tracked_j]).normalize();
        env.ang_vel[tracked_j] = Vec3::new(0.0, 0.0, 4.0);
        engine.arm_transition_from_envelope(&env, sk.len(), FlowTransition::default());

        let mut peak_abs_z = 0.0f32;
        for step in 10..100 {
            let inp = make_input(step as f32 * dt);
            engine.step_fpinst04_aux(
                &model,
                &inp,
                &style,
                1.4,
                dt,
                &joint_map,
                &mut scratch,
                &mut hyst,
                &bus,
                &mut pose,
                &mut events,
            );
            peak_abs_z = peak_abs_z.max(pose.ang_vel[tracked_j].z.abs());
        }

        // Reusing `out` must never accumulate spring velocity corrections across ticks.
        assert!(
            peak_abs_z <= 6.0,
            "spring velocity corrections accumulated onto reused out: peak_abs_z={peak_abs_z}"
        );
        // Once settled (~1.5s = 10+ halflives), active_joints must clear automatically.
        assert_eq!(
            engine.inertializer().active_joints,
            0,
            "inertializer did not clear active_joints after settling"
        );
        assert_eq!(engine.inertializer().max_offset_rad(), 0.0);

        // 3. Move the neural input in the opposite direction after settling; tracking must resume.
        for step in 0..8 {
            if step == 7 {
                prev_rot = pose.rot;
            }
            let t = 1.2 - step as f32 * dt; // reversed time => opposite angular velocity
            let inp = make_input(t);
            engine.step_fpinst04_aux(
                &model,
                &inp,
                &style,
                1.4,
                dt,
                &joint_map,
                &mut scratch,
                &mut hyst,
                &bus,
                &mut pose,
                &mut events,
            );
        }
        let resumed_w = quat_log(pose.rot[tracked_j] * prev_rot[tracked_j].inverse()) / dt;
        assert!(resumed_w.length() > 1e-3, "expected moving joint after settle, got {resumed_w:?}");
        assert!(
            (pose.ang_vel[tracked_j] - resumed_w).length() < 1e-3,
            "ang_vel tracking did not resume after settle: got {:?} vs {resumed_w:?}",
            pose.ang_vel[tracked_j]
        );

        // 4. Subsequent arm_transition must inherit the freshly resumed momentum.
        engine.arm_transition(FlowTransition::default());
        let inp = make_input(1.2 - 8.0 * dt);
        engine.step_fpinst04_aux(
            &model,
            &inp,
            &style,
            1.4,
            dt,
            &joint_map,
            &mut scratch,
            &mut hyst,
            &bus,
            &mut pose,
            &mut events,
        );
        let inherited = engine.inertializer().rot_vel[tracked_j];
        assert!(
            inherited.length() > 1e-4,
            "subsequent transition did not inherit resumed velocity: {inherited:?}"
        );
    }

    #[test]
    fn step_fpinst_aux_accepts_fpinst08_slice_input() {
        use crate::flow_engine::flat_mlp::{
            FPINST04_AUX_OUT, FPINST04_FUSED_OUT, FPINST04_POSE_OUT, FPINST04_VERSION,
            FPINST08_IN, FPINST08_MAGIC,
        };
        let sk = own::skeleton();
        let joint_map = SkeletonJointMap::build(&sk);
        let sizes = [FPINST08_IN, 32, 32, 32, 32, 32, FPINST04_FUSED_OUT];
        let mut buf = Vec::new();
        buf.extend_from_slice(FPINST08_MAGIC);
        buf.extend_from_slice(&FPINST04_VERSION.to_le_bytes());
        buf.extend_from_slice(&0b10u32.to_le_bytes()); // FLAG_PHASE_CONTACT_AUX
        buf.extend_from_slice(&(sizes.len() as u32).to_le_bytes());
        for d in sizes {
            buf.extend_from_slice(&(d as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(FPINST04_POSE_OUT as u32).to_le_bytes());
        buf.extend_from_slice(&(FPINST04_AUX_OUT as u32).to_le_bytes());
        buf.extend_from_slice(&144u32.to_le_bytes());
        let src = b"engine-fpinst08-test";
        buf.extend_from_slice(&(src.len() as u32).to_le_bytes());
        buf.extend_from_slice(src);
        let meta = br#"{"phase_contact_aux":true}"#;
        buf.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        buf.extend_from_slice(meta);
        for _ in 0..FPINST08_IN {
            buf.extend_from_slice(&0.0f32.to_le_bytes());
        }
        for _ in 0..FPINST08_IN {
            buf.extend_from_slice(&1.0f32.to_le_bytes());
        }
        for pair in sizes.windows(2) {
            for _ in 0..(pair[0] * pair[1]) {
                buf.extend_from_slice(&0.0f32.to_le_bytes());
            }
            if pair[1] == FPINST04_FUSED_OUT {
                for _ in 0..22 {
                    for v in [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0] {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
                for v in [0.6f32, 0.8, 3.0, -3.0] {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            } else {
                for _ in 0..pair[1] {
                    buf.extend_from_slice(&0.0f32.to_le_bytes());
                }
            }
        }

        let model = FpinstModel::from_bytes(&buf).expect("valid FPINST08");
        let mut engine = FlowEngine::new(sk.len());
        let mut scratch = MlpScratch::new();
        let mut hyst = ContactHysteresis::default();
        let bus = FlowBus::default();
        let mut pose = PoseFrame::new(sk.len());
        let mut events = EventSink::new();
        let inp = [0.2f32; FPINST08_IN];

        let (aux, locks) = engine.step_fpinst_aux(
            &model,
            &inp,
            &StyleVector::default(),
            1.2,
            1.0 / 60.0,
            &joint_map,
            &mut scratch,
            &mut hyst,
            &bus,
            &mut pose,
            &mut events,
        );
        assert!((aux.sin_phase - 0.6).abs() < 1e-5);
        assert!((aux.cos_phase - 0.8).abs() < 1e-5);
        assert_eq!(locks, [true, false]);
        assert!(pose.contact.contains(ContactFlags::LEFT_FOOT));
        assert!(!pose.contact.contains(ContactFlags::RIGHT_FOOT));
        assert!(pose.rot[..sk.len()].iter().all(|q| q.is_finite() && (q.length() - 1.0).abs() < 1e-5));
    }
}
