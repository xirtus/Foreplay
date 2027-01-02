// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Runtime spatial motion warping and contact IK.
//!
//! Adjusts a posed skeleton toward world-space foot, hand, and pelvis contact
//! targets over C2 quintic Hermite time windows. Root translation is
//! compensated analytically (within configured limits) before per-limb IK so
//! high steps, ledges, seats, and hand props stay within anatomical reach
//! without bone stretching or hyperextension.

#![forbid(unsafe_code)]

use crate::ik;
use crate::skeleton::{Globals, Leg, Skeleton, yaw_quat};
use bevy_math::{Quat, Vec3};

const NUM_LIMBS: usize = 5;
const MIN_SPAN: f32 = 1e-6;
const MIN_BONE_LEN: f32 = 1e-4;
const MAX_IK_REACH_FRAC: f32 = 0.9985;
const MIN_IK_REACH_FRAC: f32 = 0.05;
const MIN_ARM_CLEARANCE: f32 = 0.02;

/// Limb or body anchor driven by a [`WarpTarget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WarpLimb {
    LeftFoot,
    RightFoot,
    LeftHand,
    RightHand,
    Pelvis,
}

impl WarpLimb {
    #[inline]
    fn index(self) -> usize {
        match self {
            Self::LeftFoot => 0,
            Self::RightFoot => 1,
            Self::LeftHand => 2,
            Self::RightHand => 3,
            Self::Pelvis => 4,
        }
    }
}

/// C2 quintic Hermite contact envelope over `[start_t, end_t]`, peaking at
/// `1.0` at `contact_t` with zero value, first derivative, and second
/// derivative at `start_t`, `contact_t`, and `end_t`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarpWindow {
    pub start_t: f32,
    pub contact_t: f32,
    pub end_t: f32,
}

impl Default for WarpWindow {
    fn default() -> Self {
        Self {
            start_t: 0.0,
            contact_t: 0.5,
            end_t: 1.0,
        }
    }
}

impl WarpWindow {
    /// Creates a new warp window covering `[start_t, end_t]` with full weight
    /// at `contact_t`.
    pub const fn new(start_t: f32, contact_t: f32, end_t: f32) -> Self {
        Self {
            start_t,
            contact_t,
            end_t,
        }
    }

    /// Evaluates the C2 quintic Hermite envelope at time `t`.
    ///
    /// Returns `0.0` outside `[start_t, end_t]` or for non-finite / inverted
    /// windows, and handles zero-width half-windows without dividing by zero.
    #[inline]
    pub fn weight(&self, t: f32) -> f32 {
        if !t.is_finite()
            || !self.start_t.is_finite()
            || !self.contact_t.is_finite()
            || !self.end_t.is_finite()
        {
            return 0.0;
        }
        if self.start_t > self.contact_t || self.contact_t > self.end_t {
            return 0.0;
        }
        if t < self.start_t || t > self.end_t {
            return 0.0;
        }
        if t <= self.contact_t {
            let span = self.contact_t - self.start_t;
            if span <= MIN_SPAN {
                return 1.0;
            }
            quintic((t - self.start_t) / span)
        } else {
            let span = self.end_t - self.contact_t;
            if span <= MIN_SPAN {
                return 0.0;
            }
            1.0 - quintic((t - self.contact_t) / span)
        }
    }
}

/// Spatial contact goal for a single limb or pelvis over a [`WarpWindow`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarpTarget {
    pub limb: WarpLimb,
    pub world_pos: Vec3,
    pub surface_normal: Vec3,
    pub grip_rot: Option<Quat>,
    pub window: WarpWindow,
    pub max_reach_scale: f32,
}

impl Default for WarpTarget {
    fn default() -> Self {
        Self {
            limb: WarpLimb::LeftFoot,
            world_pos: Vec3::ZERO,
            surface_normal: Vec3::Y,
            grip_rot: None,
            window: WarpWindow::default(),
            max_reach_scale: WarpLimits::default().default_reach_scale,
        }
    }
}

impl WarpTarget {
    /// Creates a target for `limb` at `world_pos` active over `window`.
    pub fn new(limb: WarpLimb, world_pos: Vec3, window: WarpWindow) -> Self {
        Self {
            limb,
            world_pos,
            window,
            ..Self::default()
        }
    }

    /// Sets the contact surface normal (used for foot pitch/roll alignment).
    pub fn with_surface_normal(mut self, surface_normal: Vec3) -> Self {
        self.surface_normal = surface_normal;
        self
    }

    /// Sets an optional world-space target orientation for a hand grip.
    pub fn with_grip_rot(mut self, grip_rot: Quat) -> Self {
        self.grip_rot = Some(grip_rot);
        self
    }

    /// Sets the maximum fraction of total limb length permitted before clamping.
    pub fn with_max_reach_scale(mut self, max_reach_scale: f32) -> Self {
        self.max_reach_scale = max_reach_scale;
        self
    }
}

/// Anatomical and root-compensation bounds applied by [`MotionWarper`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarpLimits {
    pub max_root_vertical_m: f32,
    pub max_root_horizontal_m: f32,
    pub max_foot_tilt_rad: f32,
    pub default_reach_scale: f32,
}

impl Default for WarpLimits {
    fn default() -> Self {
        Self {
            max_root_vertical_m: 0.55,
            max_root_horizontal_m: 0.35,
            max_foot_tilt_rad: 0.60,
            default_reach_scale: 0.985,
        }
    }
}

impl WarpLimits {
    fn sanitized(self) -> Self {
        let def = Self::default();
        Self {
            max_root_vertical_m: if self.max_root_vertical_m.is_finite() {
                self.max_root_vertical_m.max(0.0)
            } else {
                def.max_root_vertical_m
            },
            max_root_horizontal_m: if self.max_root_horizontal_m.is_finite() {
                self.max_root_horizontal_m.max(0.0)
            } else {
                def.max_root_horizontal_m
            },
            max_foot_tilt_rad: if self.max_foot_tilt_rad.is_finite() {
                self.max_foot_tilt_rad.clamp(0.0, std::f32::consts::FRAC_PI_2)
            } else {
                def.max_foot_tilt_rad
            },
            default_reach_scale: sanitize_reach_scale(
                self.default_reach_scale,
                def.default_reach_scale,
            ),
        }
    }
}

/// Summary metrics emitted by [`MotionWarper::apply_to_skeleton`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WarpReport {
    pub applied_targets: usize,
    pub root_offset: Vec3,
    pub max_residual_m: f32,
    pub clamped_count: usize,
}

#[derive(Clone, Copy, Debug)]
struct LimbBlend {
    active: bool,
    weight_sum: f32,
    weight_max: f32,
    pos_sum: Vec3,
    normal_sum: Vec3,
    grip_rot: Option<Quat>,
    grip_weight_sum: f32,
    reach_scale_sum: f32,
}

impl Default for LimbBlend {
    fn default() -> Self {
        Self {
            active: false,
            weight_sum: 0.0,
            weight_max: 0.0,
            pos_sum: Vec3::ZERO,
            normal_sum: Vec3::ZERO,
            grip_rot: None,
            grip_weight_sum: 0.0,
            reach_scale_sum: 0.0,
        }
    }
}

impl LimbBlend {
    fn add(&mut self, target: &WarpTarget, weight: f32, default_reach: f32) {
        if !target.world_pos.is_finite() || !weight.is_finite() || weight <= 0.0 {
            return;
        }
        let n = sanitize_unit(target.surface_normal, Vec3::Y);
        let reach = sanitize_reach_scale(target.max_reach_scale, default_reach);

        self.active = true;
        self.weight_sum += weight;
        self.weight_max = self.weight_max.max(weight);
        self.pos_sum += target.world_pos * weight;
        self.normal_sum += n * weight;
        self.reach_scale_sum += reach * weight;

        if let Some(q) = target.grip_rot.and_then(try_sanitize_quat) {
            self.grip_rot = Some(match self.grip_rot {
                None => q,
                Some(prev) => {
                    let denom = (self.grip_weight_sum + weight).max(MIN_SPAN);
                    let t = (weight / denom).clamp(0.0, 1.0);
                    let aligned = if prev.dot(q) < 0.0 { -q } else { q };
                    sanitize_quat(prev.slerp(aligned, t))
                }
            });
            self.grip_weight_sum += weight;
        }
    }

    fn resolve(self) -> Option<ResolvedTarget> {
        if !self.active || self.weight_sum <= 0.0 || !self.weight_sum.is_finite() {
            return None;
        }
        let inv = 1.0 / self.weight_sum;
        let world_pos = sanitize_vec3(self.pos_sum * inv, Vec3::ZERO);
        Some(ResolvedTarget {
            weight: self.weight_max.clamp(0.0, 1.0),
            world_pos,
            surface_normal: sanitize_unit(self.normal_sum, Vec3::Y),
            grip_rot: self.grip_rot,
            max_reach_scale: sanitize_reach_scale(
                self.reach_scale_sum * inv,
                MAX_IK_REACH_FRAC,
            ),
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct ResolvedTarget {
    weight: f32,
    world_pos: Vec3,
    surface_normal: Vec3,
    grip_rot: Option<Quat>,
    max_reach_scale: f32,
}

#[derive(Clone, Copy, Debug)]
struct ArmChain {
    upper: usize,
    fore: usize,
    hand: usize,
}

/// Reusable runtime motion warper with zero steady-state allocations.
#[derive(Clone, Debug)]
pub struct MotionWarper {
    pub limits: WarpLimits,
    targets: Vec<WarpTarget>,
    anim_pos: Vec<Vec3>,
    anim_rot: Vec<Quat>,
}

impl Default for MotionWarper {
    fn default() -> Self {
        Self::new(WarpLimits::default())
    }
}

impl MotionWarper {
    /// Creates a new motion warper with the provided compensation limits.
    pub fn new(limits: WarpLimits) -> Self {
        Self {
            limits: limits.sanitized(),
            targets: Vec::new(),
            anim_pos: Vec::new(),
            anim_rot: Vec::new(),
        }
    }

    /// Removes all queued warp targets while retaining backing capacity.
    pub fn clear(&mut self) {
        self.targets.clear();
    }

    /// Appends a warp target to the active set.
    pub fn push_target(&mut self, target: WarpTarget) {
        self.targets.push(target);
    }

    /// Returns the currently registered warp targets.
    pub fn targets(&self) -> &[WarpTarget] {
        &self.targets
    }

    /// Replaces the active target list without freeing capacity.
    pub fn set_targets(&mut self, targets: &[WarpTarget]) {
        self.targets.clear();
        self.targets.extend_from_slice(targets);
    }

    /// Applies all active contact targets at time `t_sec` to the pose
    /// `(root_pos, rot)`, keeping `g` strictly synchronized with `sk.fk`.
    pub fn apply_to_skeleton(
        &mut self,
        sk: &Skeleton,
        root_pos: &mut Vec3,
        rot: &mut [Quat],
        g: &mut Globals,
        t_sec: f32,
    ) -> WarpReport {
        if rot.len() < sk.len() || sk.parents.len() < sk.len() || sk.offsets.len() < sk.len() {
            return WarpReport::default();
        }

        let limits = self.limits.sanitized();
        let n = sk.len();
        if n == 0 {
            *root_pos = sanitize_vec3(*root_pos, Vec3::ZERO);
            return WarpReport::default();
        }

        // Sanitize incoming pose before running FK so bad upstream inputs
        // never propagate into limb solvers.
        *root_pos = sanitize_vec3(*root_pos, Vec3::ZERO);
        for q in &mut rot[..n] {
            *q = sanitize_quat(*q);
        }

        sk.fk(*root_pos, rot, g);
        sanitize_globals(g);

        // Snapshot animated globals into reusable scratch buffers.
        self.anim_pos.clear();
        self.anim_pos.extend_from_slice(&g.pos[..n]);
        self.anim_rot.clear();
        self.anim_rot.extend_from_slice(&g.rot[..n]);

        // Blend active targets per limb (stack-allocated, zero heap churn).
        let mut blends = [LimbBlend::default(); NUM_LIMBS];
        for target in &self.targets {
            let w = target.window.weight(t_sec);
            if w > 0.0 {
                blends[target.limb.index()].add(target, w, limits.default_reach_scale);
            }
        }

        let resolved: [Option<ResolvedTarget>; NUM_LIMBS] = [
            blends[0].resolve(),
            blends[1].resolve(),
            blends[2].resolve(),
            blends[3].resolve(),
            blends[4].resolve(),
        ];

        if resolved.iter().all(Option::is_none) {
            return WarpReport::default();
        }

        // Resolve anatomical chains with static candidate slices (no allocations).
        let legs = [find_leg(sk, true), find_leg(sk, false)];
        let arms = [find_arm(sk, true), find_arm(sk, false)];

        let mut report = WarpReport::default();

        // 1. Compute analytical root offset (pelvis + dual-foot lift + reach).
        let mut root_offset = Vec3::ZERO;
        let mut pelvis_goal: Option<Vec3> = None;

        if let Some(pelvis) = resolved[WarpLimb::Pelvis.index()] {
            let goal = self.anim_pos[0].lerp(pelvis.world_pos, pelvis.weight);
            root_offset = goal - self.anim_pos[0];
            pelvis_goal = Some(goal);
        } else if let (Some(lf), Some(rf)) = (
            resolved[WarpLimb::LeftFoot.index()],
            resolved[WarpLimb::RightFoot.index()],
        ) {
            if let (Some(l_leg), Some(r_leg)) = (legs[0], legs[1]) {
                let l_dy = (lf.world_pos.y - self.anim_pos[l_leg.ankle].y) * lf.weight;
                let r_dy = (rf.world_pos.y - self.anim_pos[r_leg.ankle].y) * rf.weight;
                let shared_lift = l_dy.min(r_dy).max(0.0);
                root_offset.y += shared_lift;
            }
        }

        // Horizontal pull pass so slightly distant foot/hand goals come into reach.
        let mut horiz_pull = Vec3::ZERO;
        for side in 0..2 {
            if let (Some(target), Some(leg)) = (resolved[side], legs[side]) {
                if let Some((_, max_r)) =
                    leg_reach_bounds(sk, leg, target.max_reach_scale)
                {
                    let goal = self.anim_pos[leg.ankle].lerp(target.world_pos, target.weight);
                    let base = self.anim_pos[leg.hip] + root_offset + horiz_pull;
                    horiz_pull += needed_horizontal_pull(goal - base, max_r);
                }
            }
        }
        for side in 0..2 {
            if let (Some(target), Some(arm)) = (resolved[2 + side], arms[side]) {
                if let Some((_, max_r)) = arm_reach_bounds(sk, arm, target.max_reach_scale) {
                    let goal = self.anim_pos[arm.hand].lerp(target.world_pos, target.weight);
                    let base = self.anim_pos[arm.upper] + root_offset + horiz_pull;
                    horiz_pull += needed_horizontal_pull(goal - base, max_r);
                }
            }
        }
        root_offset += clamp_horizontal(horiz_pull, limits.max_root_horizontal_m);

        // Vertical compensation pass so low steps, high ledges, and crouched
        // reaches stay inside anatomical limb length.
        let mut needed_drop = 0.0_f32;
        let mut needed_lift = 0.0_f32;
        for side in 0..2 {
            if let (Some(target), Some(leg)) = (resolved[side], legs[side]) {
                if let Some((_, max_r)) = leg_reach_bounds(sk, leg, target.max_reach_scale) {
                    let goal = self.anim_pos[leg.ankle].lerp(target.world_pos, target.weight);
                    let base = self.anim_pos[leg.hip] + root_offset;
                    let delta = goal - base;
                    let horiz_sq = delta.x * delta.x + delta.z * delta.z;
                    if horiz_sq <= max_r * max_r {
                        let vert_cap = (max_r * max_r - horiz_sq).max(0.0).sqrt();
                        if delta.y < -vert_cap {
                            needed_drop = needed_drop.max(-delta.y - vert_cap);
                        } else if delta.y > vert_cap {
                            needed_lift = needed_lift.max(delta.y - vert_cap);
                        }
                    } else if delta.y < 0.0 {
                        needed_drop = needed_drop.max(-delta.y);
                    } else if delta.y > 0.0 {
                        needed_lift = needed_lift.max(delta.y);
                    }
                }
            }
        }
        for side in 0..2 {
            if let (Some(target), Some(arm)) = (resolved[2 + side], arms[side]) {
                if let Some((_, max_r)) = arm_reach_bounds(sk, arm, target.max_reach_scale) {
                    let goal = self.anim_pos[arm.hand].lerp(target.world_pos, target.weight);
                    let base = self.anim_pos[arm.upper] + root_offset;
                    let delta = goal - base;
                    if delta.length() > max_r {
                        let horiz_sq = delta.x * delta.x + delta.z * delta.z;
                        if horiz_sq <= max_r * max_r {
                            let vert_cap = (max_r * max_r - horiz_sq).max(0.0).sqrt();
                            if delta.y < -vert_cap {
                                needed_drop = needed_drop.max(-delta.y - vert_cap);
                            } else if delta.y > vert_cap {
                                needed_lift = needed_lift.max(delta.y - vert_cap);
                            }
                        }
                    }
                }
            }
        }

        // Prioritize downward drop when legs would otherwise float/stretch.
        if needed_drop > 0.0 {
            root_offset.y -= needed_drop;
        } else if needed_lift > 0.0 {
            root_offset.y += needed_lift;
        }

        let raw_offset = root_offset;
        root_offset = clamp_root_offset(root_offset, limits);
        let root_clamped = (root_offset - raw_offset).length_squared() > 1e-8;

        *root_pos = sanitize_vec3(*root_pos + root_offset, *root_pos);
        sk.fk(*root_pos, rot, g);

        report.root_offset = root_offset;

        if let Some(goal) = pelvis_goal {
            let res = (g.pos[0] - goal).length();
            report.applied_targets += 1;
            report.max_residual_m = report.max_residual_m.max(res);
            if root_clamped {
                report.clamped_count += 1;
            }
        }

        // 2. Solve foot contacts via two-bone leg IK + surface-normal tilt.
        for side in 0..2 {
            let (Some(target), Some(leg)) = (resolved[side], legs[side]) else {
                continue;
            };
            let Some((min_r, max_r)) = leg_reach_bounds(sk, leg, target.max_reach_scale) else {
                continue;
            };
            let desired_goal = self.anim_pos[leg.ankle].lerp(target.world_pos, target.weight);
            let hip_pos = g.pos[leg.hip];
            let (clamped_goal, was_clamped) = clamp_target_distance(
                hip_pos,
                desired_goal,
                self.anim_pos[leg.ankle] - self.anim_pos[leg.hip],
                min_r,
                max_r,
            );
            if was_clamped {
                report.clamped_count += 1;
            }

            ik::two_bone(sk, rot, g, *root_pos, leg, clamped_goal);
            sanitize_slice_quats(rot);

            // Align foot pitch/roll to the surface while preserving animated yaw.
            let anim_foot = self.anim_rot[leg.ankle];
            let tilt = clamped_tilt(target.surface_normal, limits.max_foot_tilt_rad);
            let anim_yaw = yaw_quat(foot_yaw(anim_foot));
            let aligned_raw = sanitize_quat(tilt * anim_yaw);
            let aligned_foot = if anim_foot.dot(aligned_raw) < 0.0 {
                -aligned_raw
            } else {
                aligned_raw
            };
            let desired_foot = sanitize_quat(anim_foot.slerp(aligned_foot, target.weight));
            let knee_global = g.rot[leg.knee];
            rot[leg.ankle] = sanitize_quat(knee_global.inverse() * desired_foot);
            sk.fk(*root_pos, rot, g);

            let res = (g.pos[leg.ankle] - desired_goal).length();
            report.applied_targets += 1;
            report.max_residual_m = report.max_residual_m.max(res);
        }

        // 3. Solve hand contacts via two-bone arm IK, converting global
        //    rotations back to local `rot[]` and re-running FK.
        for side in 0..2 {
            let (Some(target), Some(arm)) = (resolved[2 + side], arms[side]) else {
                continue;
            };
            let Some((min_r, max_r)) = arm_reach_bounds(sk, arm, target.max_reach_scale) else {
                continue;
            };
            let desired_goal = self.anim_pos[arm.hand].lerp(target.world_pos, target.weight);
            let shoulder_pos = g.pos[arm.upper];
            let (clamped_goal, was_clamped) = clamp_target_distance(
                shoulder_pos,
                desired_goal,
                self.anim_pos[arm.hand] - self.anim_pos[arm.upper],
                min_r,
                max_r,
            );
            if was_clamped {
                report.clamped_count += 1;
            }

            let parent_upper_rot = sk.parents[arm.upper].map_or(Quat::IDENTITY, |p| g.rot[p]);
            let anim_hand_rot = self.anim_rot[arm.hand];
            let side_sign = if side == 0 { 1.0_f32 } else { -1.0_f32 };
            let hips_rot = g.rot[0];
            let forward = sanitize_unit(hips_rot * Vec3::Z, Vec3::Z);
            let outward = sanitize_unit(hips_rot * Vec3::X, Vec3::X) * side_sign;
            let preferred_pole = sanitize_unit(
                -forward * 0.8 + outward * 0.5 + Vec3::NEG_Y * 0.3,
                Vec3::NEG_Z,
            );
            let elbow_pole = blended_elbow_pole(
                self.anim_pos[arm.upper],
                self.anim_pos[arm.fore],
                self.anim_pos[arm.hand],
                preferred_pole,
                target.weight,
            );

            ik::limb(
                sk,
                g,
                [arm.upper, arm.fore, arm.hand],
                clamped_goal,
                elbow_pole,
            );

            let new_upper_global = sanitize_quat(g.rot[arm.upper]);
            let new_fore_global = sanitize_quat(g.rot[arm.fore]);
            rot[arm.upper] = sanitize_quat(parent_upper_rot.inverse() * new_upper_global);
            rot[arm.fore] = sanitize_quat(new_upper_global.inverse() * new_fore_global);
            sk.fk(*root_pos, rot, g);

            // Preserve or blend hand orientation after forearm update.
            let desired_hand_global = match target.grip_rot {
                Some(grip) => {
                    let g_q = sanitize_quat(grip);
                    let aligned = if anim_hand_rot.dot(g_q) < 0.0 { -g_q } else { g_q };
                    sanitize_quat(anim_hand_rot.slerp(aligned, target.weight))
                }
                None => anim_hand_rot,
            };
            rot[arm.hand] = sanitize_quat(g.rot[arm.fore].inverse() * desired_hand_global);
            sk.fk(*root_pos, rot, g);

            let res = (g.pos[arm.hand] - desired_goal).length();
            report.applied_targets += 1;
            report.max_residual_m = report.max_residual_m.max(res);
        }

        // Final finiteness guard across outputs.
        *root_pos = sanitize_vec3(*root_pos, Vec3::ZERO);
        sanitize_slice_quats(rot);
        sanitize_globals(g);
        if !report.root_offset.is_finite() {
            report.root_offset = Vec3::ZERO;
        }
        if !report.max_residual_m.is_finite() {
            report.max_residual_m = 0.0;
        }

        report
    }
}

#[inline]
fn quintic(u: f32) -> f32 {
    let x = u.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

#[inline]
fn sanitize_reach_scale(scale: f32, fallback: f32) -> f32 {
    let s = if scale.is_finite() { scale } else { fallback };
    s.clamp(0.5, MAX_IK_REACH_FRAC)
}

#[inline]
fn sanitize_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn sanitize_unit(v: Vec3, fallback: Vec3) -> Vec3 {
    if !v.is_finite() {
        return fallback;
    }
    let len_sq = v.length_squared();
    if len_sq <= MIN_SPAN * MIN_SPAN || !len_sq.is_finite() {
        fallback
    } else {
        v / len_sq.sqrt()
    }
}

#[inline]
fn try_sanitize_quat(q: Quat) -> Option<Quat> {
    if !q.is_finite() {
        return None;
    }
    let len_sq = q.length_squared();
    if len_sq <= MIN_SPAN * MIN_SPAN || !len_sq.is_finite() {
        None
    } else {
        Some(q / len_sq.sqrt())
    }
}

#[inline]
fn sanitize_quat(q: Quat) -> Quat {
    try_sanitize_quat(q).unwrap_or(Quat::IDENTITY)
}

fn sanitize_slice_quats(rot: &mut [Quat]) {
    for q in rot {
        *q = sanitize_quat(*q);
    }
}

fn sanitize_globals(g: &mut Globals) {
    for p in &mut g.pos {
        *p = sanitize_vec3(*p, Vec3::ZERO);
    }
    for q in &mut g.rot {
        *q = sanitize_quat(*q);
    }
}

fn needed_horizontal_pull(delta: Vec3, max_r: f32) -> Vec3 {
    if !delta.is_finite() || !max_r.is_finite() || max_r <= 0.0 {
        return Vec3::ZERO;
    }
    if delta.length() <= max_r {
        return Vec3::ZERO;
    }
    let horiz = Vec3::new(delta.x, 0.0, delta.z);
    let h_len = horiz.length();
    if h_len <= MIN_SPAN || !h_len.is_finite() {
        return Vec3::ZERO;
    }
    let rem_y = (max_r * max_r - delta.y * delta.y).max(0.0).sqrt();
    let needed_h = (h_len - rem_y).max(0.0);
    if needed_h > 0.0 && needed_h.is_finite() {
        horiz * (needed_h / h_len)
    } else {
        Vec3::ZERO
    }
}

fn blended_elbow_pole(
    anim_upper: Vec3,
    anim_fore: Vec3,
    anim_hand: Vec3,
    preferred_pole: Vec3,
    weight: f32,
) -> Vec3 {
    let preferred = sanitize_unit(preferred_pole, Vec3::NEG_Z);
    let anim_arm_dir = sanitize_unit(anim_hand - anim_upper, Vec3::NEG_Y);
    let raw_elbow_off = anim_fore - anim_upper;
    let anim_elbow_perp = raw_elbow_off - anim_arm_dir * raw_elbow_off.dot(anim_arm_dir);
    let anim_pole = sanitize_unit(anim_elbow_perp, preferred);
    let w = if weight.is_finite() {
        weight.clamp(0.0, 1.0)
    } else {
        1.0
    };
    sanitize_unit(anim_pole.lerp(preferred, w), preferred)
}

fn clamp_horizontal(offset: Vec3, max_h: f32) -> Vec3 {
    let h_sq = offset.x * offset.x + offset.z * offset.z;
    if max_h <= 0.0 {
        return Vec3::new(0.0, offset.y, 0.0);
    }
    if h_sq > max_h * max_h && h_sq.is_finite() {
        let scale = max_h / h_sq.sqrt();
        Vec3::new(offset.x * scale, offset.y, offset.z * scale)
    } else {
        offset
    }
}

fn clamp_root_offset(offset: Vec3, limits: WarpLimits) -> Vec3 {
    let clamped_h = clamp_horizontal(sanitize_vec3(offset, Vec3::ZERO), limits.max_root_horizontal_m);
    let y = clamped_h
        .y
        .clamp(-limits.max_root_vertical_m, limits.max_root_vertical_m);
    Vec3::new(clamped_h.x, y, clamped_h.z)
}

fn foot_yaw(q: Quat) -> f32 {
    let f = q * Vec3::Z;
    let h_sq = f.x * f.x + f.z * f.z;
    if h_sq.is_finite() && h_sq > MIN_SPAN * MIN_SPAN {
        f.x.atan2(f.z)
    } else {
        // Fall back to foot +X when forward is nearly vertical.
        let r = q * Vec3::X;
        let r_sq = r.x * r.x + r.z * r.z;
        if r_sq.is_finite() && r_sq > MIN_SPAN * MIN_SPAN {
            (-r.z).atan2(r.x)
        } else {
            0.0
        }
    }
}

fn clamped_tilt(normal: Vec3, max_tilt_rad: f32) -> Quat {
    let mut n = sanitize_unit(normal, Vec3::Y);
    if n.y < 0.0 {
        n = -n;
    }
    let raw = Quat::from_rotation_arc(Vec3::Y, n);
    let (axis, angle) = raw.to_axis_angle();
    if !angle.is_finite() || angle <= 1e-6 || !axis.is_finite() {
        return Quat::IDENTITY;
    }
    let clamped = angle.min(max_tilt_rad.max(0.0));
    sanitize_quat(Quat::from_axis_angle(sanitize_unit(axis, Vec3::X), clamped))
}

fn clamp_target_distance(
    base: Vec3,
    target: Vec3,
    fallback_dir: Vec3,
    min_r: f32,
    max_r: f32,
) -> (Vec3, bool) {
    let delta = target - base;
    let dist = delta.length();
    if !dist.is_finite() {
        return (base + sanitize_unit(fallback_dir, Vec3::NEG_Y) * max_r, true);
    }
    if dist > max_r {
        let dir = sanitize_unit(delta, sanitize_unit(fallback_dir, Vec3::NEG_Y));
        (base + dir * max_r, true)
    } else if dist < min_r {
        let dir = sanitize_unit(delta, sanitize_unit(fallback_dir, Vec3::NEG_Y));
        (base + dir * min_r, true)
    } else {
        (target, false)
    }
}

fn leg_reach_bounds(sk: &Skeleton, leg: Leg, reach_scale: f32) -> Option<(f32, f32)> {
    let l1 = sk.offsets[leg.knee].length();
    let l2 = sk.offsets[leg.ankle].length();
    if l1 <= MIN_BONE_LEN || l2 <= MIN_BONE_LEN || !l1.is_finite() || !l2.is_finite() {
        return None;
    }
    let total = l1 + l2;
    let min_r = ((l1 - l2).abs() + total * MIN_IK_REACH_FRAC).min(total * 0.9);
    let max_r = (total * reach_scale.clamp(0.5, MAX_IK_REACH_FRAC))
        .min((total - 1e-3).max(min_r))
        .max(min_r);
    Some((min_r, max_r))
}

fn arm_reach_bounds(sk: &Skeleton, arm: ArmChain, reach_scale: f32) -> Option<(f32, f32)> {
    let l1 = sk.offsets[arm.fore].length();
    let l2 = sk.offsets[arm.hand].length();
    if l1 <= MIN_BONE_LEN || l2 <= MIN_BONE_LEN || !l1.is_finite() || !l2.is_finite() {
        return None;
    }
    let total = l1 + l2;
    let min_r = ((l1 - l2).abs() + MIN_ARM_CLEARANCE).min(total * 0.9);
    let max_r = (total * reach_scale.clamp(0.5, MAX_IK_REACH_FRAC)).max(min_r);
    Some((min_r, max_r))
}

fn find_leg(sk: &Skeleton, left: bool) -> Option<Leg> {
    let (hip_names, knee_names, ankle_names, toe_names, mixamo_up, mixamo_knee): (
        &[&str],
        &[&str],
        &[&str],
        &[&str],
        &str,
        &str,
    ) = if left {
        (
            &["LeftUpLeg", "LeftLeg", "LeftThigh", "femur.L"],
            &["LeftShin", "LeftKnee", "LeftCalf", "tibia.L"],
            &["LeftFoot", "LeftAnkle", "talus.L"],
            &["LeftToeBase", "LeftToe", "LeftBall"],
            "LeftUpLeg",
            "LeftLeg",
        )
    } else {
        (
            &["RightUpLeg", "RightLeg", "RightThigh", "femur.R"],
            &["RightShin", "RightKnee", "RightCalf", "tibia.R"],
            &["RightFoot", "RightAnkle", "talus.R"],
            &["RightToeBase", "RightToe", "RightBall"],
            "RightUpLeg",
            "RightLeg",
        )
    };
    let hip = sk.find(hip_names)?;
    let knee = sk
        .find(knee_names)
        .or_else(|| sk.find(&[mixamo_up]).and_then(|_| sk.find(&[mixamo_knee])))?;
    let ankle = sk.find(ankle_names)?;
    let toe = sk.find(toe_names).unwrap_or(ankle);
    if hip == knee || knee == ankle || hip == ankle {
        return None;
    }
    Some(Leg {
        hip,
        knee,
        ankle,
        toe,
    })
}

fn find_arm(sk: &Skeleton, left: bool) -> Option<ArmChain> {
    let (upper_names, fore_names, hand_names): (&[&str], &[&str], &[&str]) = if left {
        (
            &["LeftArm", "LeftUpperArm", "humerus.L"],
            &["LeftForeArm", "LeftLowerArm", "radius.L"],
            &["LeftHand", "LeftWrist", "hand.L"],
        )
    } else {
        (
            &["RightArm", "RightUpperArm", "humerus.R"],
            &["RightForeArm", "RightLowerArm", "radius.R"],
            &["RightHand", "RightWrist", "hand.R"],
        )
    };
    let upper = sk.find(upper_names)?;
    let fore = sk.find(fore_names)?;
    let hand = sk.find(hand_names)?;
    if upper == fore || fore == hand || upper == hand {
        return None;
    }
    Some(ArmChain { upper, fore, hand })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::own;

    fn standing_pose() -> (Skeleton, Vec3, Vec<Quat>, Globals) {
        let sk = own::skeleton();
        let clip = own::stand(&own::Style::default());
        let root = clip.root[0];
        let rot = clip.rot[0].clone();
        let mut g = Globals::default();
        sk.fk(root, &rot, &mut g);
        (sk, root, rot, g)
    }

    fn assert_bone_lengths_preserved(sk: &Skeleton, g: &Globals) {
        for j in 0..sk.len() {
            if let Some(p) = sk.parents[j] {
                let actual = (g.pos[j] - g.pos[p]).length();
                let rest = sk.offsets[j].length();
                assert!(
                    (actual - rest).abs() < 1e-4,
                    "bone {} stretched: actual={}, rest={}",
                    sk.names[j],
                    actual,
                    rest
                );
            }
        }
    }

    fn assert_pose_finite(root: Vec3, rot: &[Quat], g: &Globals) {
        assert!(root.is_finite(), "root_pos non-finite: {root:?}");
        for (i, q) in rot.iter().enumerate() {
            assert!(q.is_finite(), "rot[{i}] non-finite: {q:?}");
        }
        for (i, p) in g.pos.iter().enumerate() {
            assert!(p.is_finite(), "g.pos[{i}] non-finite: {p:?}");
        }
        for (i, q) in g.rot.iter().enumerate() {
            assert!(q.is_finite(), "g.rot[{i}] non-finite: {q:?}");
        }
    }

    #[test]
    fn stair_heights_residual_and_no_bone_stretch() {
        for height in [0.12_f32, 0.24, 0.36] {
            let (sk, mut root, mut rot, mut g) = standing_pose();
            let lf = sk.find(&["LeftFoot"]).expect("LeftFoot");
            let goal = g.pos[lf] + Vec3::new(0.0, height, 0.10);

            let mut warper = MotionWarper::default();
            warper.push_target(WarpTarget::new(
                WarpLimb::LeftFoot,
                goal,
                WarpWindow::new(0.0, 0.5, 1.0),
            ));
            let report = warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.5);

            assert_eq!(report.applied_targets, 1);
            assert!(
                report.max_residual_m < 2e-3,
                "stair {height}m residual too high: {}",
                report.max_residual_m
            );
            assert!((g.pos[lf] - goal).length() < 2e-3);
            assert_bone_lengths_preserved(&sk, &g);
            assert_pose_finite(root, &rot, &g);
        }
    }

    #[test]
    fn sloped_terrain_surface_normal_alignment() {
        let (sk, mut root, mut rot, mut g) = standing_pose();
        let lf = sk.find(&["LeftFoot"]).expect("LeftFoot");
        let goal = g.pos[lf];
        let slope_angle = 0.28_f32;
        let slope_normal = Vec3::new(0.15, slope_angle.cos(), slope_angle.sin()).normalize();

        let mut warper = MotionWarper::default();
        warper.push_target(
            WarpTarget::new(WarpLimb::LeftFoot, goal, WarpWindow::new(0.0, 0.5, 1.0))
                .with_surface_normal(slope_normal),
        );
        let report = warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.5);
        assert_eq!(report.applied_targets, 1);
        let foot_up = g.rot[lf] * Vec3::Y;
        assert!(
            foot_up.dot(slope_normal) > 0.999,
            "foot up {foot_up:?} did not align with slope {slope_normal:?}"
        );
        assert_bone_lengths_preserved(&sk, &g);

        // Steep normal exceeding max_foot_tilt_rad must be clamped.
        let (sk, mut root, mut rot, mut g) = standing_pose();
        let limits = WarpLimits {
            max_foot_tilt_rad: 0.40,
            ..WarpLimits::default()
        };
        let steep_normal = Vec3::new(0.0, 1.1_f32.cos(), 1.1_f32.sin()).normalize();
        let mut warper = MotionWarper::new(limits);
        warper.push_target(
            WarpTarget::new(WarpLimb::LeftFoot, g.pos[lf], WarpWindow::new(0.0, 0.5, 1.0))
                .with_surface_normal(steep_normal),
        );
        warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.5);
        let clamped_angle = (g.rot[lf] * Vec3::Y).dot(Vec3::Y).clamp(-1.0, 1.0).acos();
        assert!(
            clamped_angle <= limits.max_foot_tilt_rad + 1e-3,
            "tilt {clamped_angle} exceeded limit {}",
            limits.max_foot_tilt_rad
        );
    }

    #[test]
    fn pre_tilted_foot_aligns_to_surface_without_stacking_tilt() {
        use crate::skeleton::{wrap_pi, yaw_of};

        // Case A: Foot already pitched 0.28 rad to match a 0.28 rad slope must stay at 0.28 rad.
        let (sk, mut root, mut rot, mut g) = standing_pose();
        let leg = find_leg(&sk, true).expect("left leg");
        let slope_angle = 0.28_f32;
        let slope_normal = Vec3::new(0.0, slope_angle.cos(), slope_angle.sin()).normalize();
        let pre_pitched = Quat::from_rotation_x(slope_angle);
        rot[leg.ankle] = (g.rot[leg.knee].inverse() * pre_pitched).normalize();
        sk.fk(root, &rot, &mut g);

        let mut warper = MotionWarper::default();
        warper.push_target(
            WarpTarget::new(
                WarpLimb::LeftFoot,
                g.pos[leg.ankle],
                WarpWindow::new(0.0, 0.5, 1.0),
            )
            .with_surface_normal(slope_normal),
        );
        warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.5);
        let foot_up = g.rot[leg.ankle] * Vec3::Y;
        assert!(
            foot_up.dot(slope_normal) > 0.9999,
            "pre-pitched foot stacked tilt: up={foot_up:?}, expected={slope_normal:?}"
        );
        assert_bone_lengths_preserved(&sk, &g);

        // Case B: Pre-tilted foot on a steep slope must still respect max_foot_tilt_rad.
        let (sk, mut root, mut rot, mut g) = standing_pose();
        let leg = find_leg(&sk, true).expect("left leg");
        let pre_tilted = Quat::from_rotation_x(0.35);
        rot[leg.ankle] = (g.rot[leg.knee].inverse() * pre_tilted).normalize();
        sk.fk(root, &rot, &mut g);
        let limits = WarpLimits {
            max_foot_tilt_rad: 0.40,
            ..WarpLimits::default()
        };
        let steep_normal = Vec3::new(0.0, 1.1_f32.cos(), 1.1_f32.sin()).normalize();
        let mut warper = MotionWarper::new(limits);
        warper.push_target(
            WarpTarget::new(
                WarpLimb::LeftFoot,
                g.pos[leg.ankle],
                WarpWindow::new(0.0, 0.5, 1.0),
            )
            .with_surface_normal(steep_normal),
        );
        warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.5);
        let clamped_angle = (g.rot[leg.ankle] * Vec3::Y)
            .dot(Vec3::Y)
            .clamp(-1.0, 1.0)
            .acos();
        assert!(
            clamped_angle <= limits.max_foot_tilt_rad + 1e-3,
            "pre-tilted foot exceeded clamp: {clamped_angle} > {}",
            limits.max_foot_tilt_rad
        );

        // Case C: Pitched/rolled/yawed foot on flat ground flattens up while preserving yaw.
        let (sk, mut root, mut rot, mut g) = standing_pose();
        let leg = find_leg(&sk, true).expect("left leg");
        let target_yaw = 0.65_f32;
        let pre_pose = Quat::from_rotation_y(target_yaw)
            * Quat::from_rotation_x(0.25)
            * Quat::from_rotation_z(0.15);
        rot[leg.ankle] = (g.rot[leg.knee].inverse() * pre_pose).normalize();
        sk.fk(root, &rot, &mut g);
        let mut warper = MotionWarper::default();
        warper.push_target(
            WarpTarget::new(
                WarpLimb::LeftFoot,
                g.pos[leg.ankle],
                WarpWindow::new(0.0, 0.5, 1.0),
            )
            .with_surface_normal(Vec3::Y),
        );
        warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.5);
        assert!((g.rot[leg.ankle] * Vec3::Y).dot(Vec3::Y) > 0.9999);
        assert!(
            wrap_pi(yaw_of(g.rot[leg.ankle]) - target_yaw).abs() < 1e-3,
            "expected yaw {target_yaw}, got {}",
            yaw_of(g.rot[leg.ankle])
        );

        // Vertical forward singularity falls back cleanly to foot +X.
        let vertical_fwd =
            Quat::from_rotation_y(0.40) * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        assert!(wrap_pi(foot_yaw(vertical_fwd) - 0.40).abs() < 1e-4);
    }

    #[test]
    fn hand_on_prop_contact_and_grip_rot() {
        let (sk, mut root, mut rot, mut g) = standing_pose();
        let r_arm = sk.find(&["RightArm"]).expect("RightArm");
        let r_hand = sk.find(&["RightHand"]).expect("RightHand");
        let goal = g.pos[r_arm] + Vec3::new(-0.05, -0.22, 0.30);
        let grip = Quat::from_euler(bevy_math::EulerRot::XYZ, 0.3, -0.7, 0.4).normalize();

        let mut warper = MotionWarper::default();
        warper.push_target(
            WarpTarget::new(WarpLimb::RightHand, goal, WarpWindow::new(0.0, 0.4, 1.0))
                .with_grip_rot(grip),
        );
        let report = warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.4);

        assert_eq!(report.applied_targets, 1);
        assert!(
            report.max_residual_m < 2e-3,
            "hand residual too high: {}",
            report.max_residual_m
        );
        assert!((g.pos[r_hand] - goal).length() < 2e-3);
        let rot_err = g.rot[r_hand].angle_between(grip);
        assert!(rot_err < 2e-3, "grip rotation error too high: {rot_err}");

        // Verify g matches a fresh FK from root and rot.
        let mut verify_g = Globals::default();
        sk.fk(root, &rot, &mut verify_g);
        assert!((verify_g.pos[r_hand] - g.pos[r_hand]).length() < 1e-5);
        assert!(verify_g.rot[r_hand].angle_between(g.rot[r_hand]) < 1e-5);
        assert_bone_lengths_preserved(&sk, &g);
    }

    #[test]
    fn out_of_reach_graceful_clamping() {
        let (sk, mut root, mut rot, mut g) = standing_pose();
        let limits = WarpLimits::default();
        let mut warper = MotionWarper::new(limits);
        warper.push_target(WarpTarget::new(
            WarpLimb::LeftFoot,
            Vec3::new(5.0, -3.0, 4.0),
            WarpWindow::new(0.0, 0.5, 1.0),
        ));
        warper.push_target(WarpTarget::new(
            WarpLimb::RightHand,
            Vec3::new(-4.0, 6.0, 5.0),
            WarpWindow::new(0.0, 0.5, 1.0),
        ));

        let report = warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.5);
        assert!(report.clamped_count >= 2);
        assert_eq!(report.applied_targets, 2);
        assert!(report.root_offset.y.abs() <= limits.max_root_vertical_m + 1e-5);
        let horiz = Vec3::new(report.root_offset.x, 0.0, report.root_offset.z).length();
        assert!(horiz <= limits.max_root_horizontal_m + 1e-5);
        assert_bone_lengths_preserved(&sk, &g);
        assert_pose_finite(root, &rot, &g);
    }

    #[test]
    fn c2_window_continuity_and_degenerate_safe() {
        let w = WarpWindow::new(0.2, 0.6, 1.2);
        assert_eq!(w.weight(0.1), 0.0);
        assert_eq!(w.weight(0.2), 0.0);
        assert!((w.weight(0.6) - 1.0).abs() < 1e-6);
        assert_eq!(w.weight(1.2), 0.0);
        assert_eq!(w.weight(1.5), 0.0);

        // Derivatives near boundaries vanish for C2 quintic Hermite.
        let eps = 1e-3;
        assert!((w.weight(0.2 + eps) - w.weight(0.2)) / eps < 1e-3);
        assert!((w.weight(0.6) - w.weight(0.6 - eps)) / eps < 1e-3);
        assert!((w.weight(0.6) - w.weight(0.6 + eps)) / eps < 1e-3);
        assert!((w.weight(1.2 - eps) - w.weight(1.2)) / eps < 1e-3);

        // Strictly monotone on rising and falling segments.
        let mut prev = 0.0;
        for i in 1..=20 {
            let t = 0.2 + 0.4 * (i as f32 / 20.0);
            let val = w.weight(t);
            assert!(val >= prev && val <= 1.0);
            prev = val;
        }
        prev = 1.0;
        for i in 1..=20 {
            let t = 0.6 + 0.6 * (i as f32 / 20.0);
            let val = w.weight(t);
            assert!(val <= prev && val >= 0.0);
            prev = val;
        }

        // Degenerate windows never divide by zero or return NaN.
        let point = WarpWindow::new(1.0, 1.0, 1.0);
        assert_eq!(point.weight(1.0), 1.0);
        assert_eq!(point.weight(0.9), 0.0);
        assert_eq!(point.weight(1.1), 0.0);

        let inverted = WarpWindow::new(1.0, 0.5, 0.2);
        assert_eq!(inverted.weight(0.5), 0.0);

        let half = WarpWindow::new(0.5, 0.5, 1.5);
        assert_eq!(half.weight(0.5), 1.0);
        assert_eq!(half.weight(1.5), 0.0);
        assert!(half.weight(1.0).is_finite());

        assert_eq!(w.weight(f32::NAN), 0.0);
        assert_eq!(w.weight(f32::INFINITY), 0.0);
        let nan_win = WarpWindow::new(f32::NAN, 0.5, 1.0);
        assert_eq!(nan_win.weight(0.5), 0.0);
    }

    #[test]
    fn pelvis_seat_lowering() {
        let (sk, mut root, mut rot, mut g) = standing_pose();
        let initial_hips = g.pos[0];
        let seat_hips = initial_hips - Vec3::new(0.0, 0.30, 0.0);

        let mut warper = MotionWarper::default();
        warper.push_target(WarpTarget::new(
            WarpLimb::Pelvis,
            seat_hips,
            WarpWindow::new(0.0, 0.5, 1.0),
        ));
        let report = warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.5);

        assert_eq!(report.applied_targets, 1);
        assert!((report.root_offset.y + 0.30).abs() < 1e-4);
        assert!((g.pos[0] - seat_hips).length() < 1e-4);
        assert_bone_lengths_preserved(&sk, &g);
        assert_pose_finite(root, &rot, &g);
    }

    #[test]
    fn multi_target_simultaneous_foot_and_hand_warp() {
        let (sk, mut root, mut rot, mut g) = standing_pose();
        let lf = sk.find(&["LeftFoot"]).expect("LeftFoot");
        let rf = sk.find(&["RightFoot"]).expect("RightFoot");
        let r_arm = sk.find(&["RightArm"]).expect("RightArm");
        let r_hand = sk.find(&["RightHand"]).expect("RightHand");

        let l_goal = g.pos[lf] + Vec3::new(0.0, 0.14, 0.02);
        let r_goal = g.pos[rf];
        // Slightly beyond resting arm reach so horizontal compensation + crouch engage.
        let h_goal = g.pos[r_arm] + Vec3::new(-0.02, -0.24, 0.52);

        let mut warper = MotionWarper::default();
        warper.set_targets(&[
            WarpTarget::new(WarpLimb::LeftFoot, l_goal, WarpWindow::new(0.0, 0.5, 1.0)),
            WarpTarget::new(WarpLimb::RightFoot, r_goal, WarpWindow::new(0.0, 0.5, 1.0)),
            WarpTarget::new(WarpLimb::RightHand, h_goal, WarpWindow::new(0.0, 0.5, 1.0)),
        ]);

        let report = warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.5);
        assert_eq!(report.applied_targets, 3);
        assert!(
            report.max_residual_m < 2e-3,
            "multi-target residual too high: {} (l={}, r={}, h={})",
            report.max_residual_m,
            (g.pos[lf] - l_goal).length(),
            (g.pos[rf] - r_goal).length(),
            (g.pos[r_hand] - h_goal).length(),
        );
        assert_bone_lengths_preserved(&sk, &g);
        assert_pose_finite(root, &rot, &g);
    }

    #[test]
    fn non_finite_input_sanitization() {
        let (sk, mut root, mut rot, mut g) = standing_pose();
        let mut warper = MotionWarper::new(WarpLimits {
            max_root_vertical_m: f32::NAN,
            max_root_horizontal_m: f32::INFINITY,
            max_foot_tilt_rad: f32::NAN,
            default_reach_scale: f32::NAN,
        });
        warper.set_targets(&[
            WarpTarget::new(
                WarpLimb::LeftFoot,
                Vec3::new(f32::NAN, 0.2, f32::INFINITY),
                WarpWindow::new(0.0, 0.5, 1.0),
            )
            .with_surface_normal(Vec3::new(f32::NAN, f32::NEG_INFINITY, 0.0))
            .with_max_reach_scale(f32::NAN),
            WarpTarget::new(
                WarpLimb::RightHand,
                Vec3::new(0.1, f32::INFINITY, 0.2),
                WarpWindow::new(0.0, 0.5, 1.0),
            )
            .with_grip_rot(Quat::from_xyzw(f32::NAN, 0.0, 0.0, f32::INFINITY)),
        ]);

        let report = warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.5);
        assert_eq!(report.applied_targets, 0);
        assert_pose_finite(root, &rot, &g);

        // NaN timestamp and NaN root input are also sanitized cleanly.
        let mut nan_root = Vec3::new(f32::NAN, 1.0, f32::INFINITY);
        let report_t = warper.apply_to_skeleton(&sk, &mut nan_root, &mut rot, &mut g, f32::NAN);
        assert_eq!(report_t.applied_targets, 0);
        assert_pose_finite(nan_root, &rot, &g);

        // Finite position with non-finite normal / grip / reach falls back safely.
        let (sk, mut root, mut rot, mut g) = standing_pose();
        let lf = sk.find(&["LeftFoot"]).expect("LeftFoot");
        let valid_goal = g.pos[lf] + Vec3::new(0.0, 0.12, 0.0);
        warper.set_targets(&[WarpTarget::new(
            WarpLimb::LeftFoot,
            valid_goal,
            WarpWindow::new(0.0, 0.5, 1.0),
        )
        .with_surface_normal(Vec3::new(f32::NAN, 0.0, 0.0))
        .with_grip_rot(Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0))
        .with_max_reach_scale(f32::NAN)]);
        let report_fb = warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.5);
        assert_eq!(report_fb.applied_targets, 1);
        assert!(report_fb.max_residual_m < 2e-3);
        assert_pose_finite(root, &rot, &g);
    }

    #[test]
    fn missing_joints_handled_gracefully() {
        let sk = Skeleton {
            names: vec!["Hips".into()],
            parents: vec![None],
            offsets: vec![Vec3::ZERO],
        };
        let mut root = Vec3::new(0.0, 1.0, 0.0);
        let mut rot = vec![Quat::IDENTITY];
        let mut g = Globals::default();

        let mut warper = MotionWarper::default();
        warper.set_targets(&[
            WarpTarget::new(
                WarpLimb::LeftFoot,
                Vec3::new(0.1, 0.2, 0.0),
                WarpWindow::new(0.0, 0.5, 1.0),
            ),
            WarpTarget::new(
                WarpLimb::RightHand,
                Vec3::new(-0.2, 1.3, 0.3),
                WarpWindow::new(0.0, 0.5, 1.0),
            ),
        ]);

        let report = warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.5);
        assert_eq!(report.applied_targets, 0);
        assert_pose_finite(root, &rot, &g);
    }

    #[test]
    fn overlapping_targets_and_buffer_reuse() {
        let (sk, mut root, mut rot, mut g) = standing_pose();
        let lf = sk.find(&["LeftFoot"]).expect("LeftFoot");
        let base_pos = g.pos[lf];
        let g1 = base_pos + Vec3::new(0.0, 0.10, 0.0);
        let g2 = base_pos + Vec3::new(0.0, 0.30, 0.0);

        let mut warper = MotionWarper::default();
        warper.set_targets(&[
            WarpTarget::new(WarpLimb::LeftFoot, g1, WarpWindow::new(0.0, 0.5, 1.0)),
            WarpTarget::new(WarpLimb::LeftFoot, g2, WarpWindow::new(0.0, 0.5, 1.0)),
        ]);

        let r1 = warper.apply_to_skeleton(&sk, &mut root, &mut rot, &mut g, 0.5);
        assert_eq!(r1.applied_targets, 1);
        assert!((g.pos[lf].y - (base_pos.y + 0.20)).abs() < 2e-3);

        // Reuse the warper via clear + push_target for a subsequent frame.
        warper.clear();
        assert!(warper.targets().is_empty());
        let (sk, mut root2, mut rot2, mut g2_buf) = standing_pose();
        warper.push_target(WarpTarget::new(
            WarpLimb::LeftFoot,
            g1,
            WarpWindow::new(0.0, 0.5, 1.0),
        ));
        let r2 = warper.apply_to_skeleton(&sk, &mut root2, &mut rot2, &mut g2_buf, 0.5);
        assert_eq!(r2.applied_targets, 1);
        assert!((g2_buf.pos[lf] - g1).length() < 2e-3);
        assert_bone_lengths_preserved(&sk, &g2_buf);
    }

    #[test]
    fn pythagorean_horizontal_pull_exact_and_vertical_safe() {
        // Diagonal out-of-reach delta pulls horizontally to exact max_r.
        let max_r = 0.8_f32;
        let delta = Vec3::new(0.6, -0.7, 0.0);
        let pull = needed_horizontal_pull(delta, max_r);
        let remaining = delta - pull;
        assert!(
            (remaining.length() - max_r).abs() < 1e-5,
            "expected remaining distance {max_r}, got {}",
            remaining.length()
        );
        assert_eq!(pull.y, 0.0);
        assert!(pull.is_finite());

        // When |delta.y| >= max_r, clamp cleanly to full horizontal offset without NaN.
        let tall_delta = Vec3::new(0.3, -1.2, 0.4);
        let tall_pull = needed_horizontal_pull(tall_delta, max_r);
        assert!(tall_pull.is_finite());
        assert!((tall_pull - Vec3::new(0.3, 0.0, 0.4)).length() < 1e-5);

        // Within reach, zero pull.
        assert_eq!(needed_horizontal_pull(Vec3::new(0.2, -0.4, 0.1), max_r), Vec3::ZERO);
        // Non-finite and overflow-prone vertical deltas never produce NaN.
        assert_eq!(needed_horizontal_pull(Vec3::new(f32::NAN, 0.0, 0.0), max_r), Vec3::ZERO);
        let huge_pull = needed_horizontal_pull(Vec3::new(0.25, 1e25, -0.15), max_r);
        assert!(huge_pull.is_finite());
        assert!((huge_pull - Vec3::new(0.25, 0.0, -0.15)).length() < 1e-5);
    }

    #[test]
    fn arm_elbow_pole_blends_smoothly_from_animated_plane() {
        let upper = Vec3::new(0.0, 1.4, 0.0);
        let fore = Vec3::new(0.2, 1.15, 0.0);
        let hand = Vec3::new(0.0, 0.9, 0.0);
        let preferred = Vec3::NEG_Z;

        let p0 = blended_elbow_pole(upper, fore, hand, preferred, 0.0);
        let p_low = blended_elbow_pole(upper, fore, hand, preferred, 0.05);
        let p_mid = blended_elbow_pole(upper, fore, hand, preferred, 0.5);
        let p1 = blended_elbow_pole(upper, fore, hand, preferred, 1.0);

        assert!((p0 - Vec3::X).length() < 1e-5);
        assert!(p_low.dot(Vec3::X) > 0.99);
        assert!((p_mid.dot(Vec3::X) - p_mid.dot(preferred)).abs() < 1e-5);
        assert!((p1 - preferred).length() < 1e-5);

        // Straight animated arm and antiparallel poles fall back cleanly.
        let straight_fore = Vec3::new(0.0, 1.15, 0.0);
        assert!((blended_elbow_pole(upper, straight_fore, hand, preferred, 0.1) - preferred).length() < 1e-5);
        let opp_fore = Vec3::new(0.0, 1.15, 0.2);
        let mid_opp = blended_elbow_pole(upper, opp_fore, hand, preferred, 0.5);
        assert!(mid_opp.is_finite());
        assert!((mid_opp - preferred).length() < 1e-5);
    }

    #[test]
    fn short_slice_returns_without_side_effects() {
        let sk = own::skeleton();
        assert!(sk.len() > 1);
        let sentinel_q = Quat::from_xyzw(f32::NAN, 2.0, 0.0, 0.0);
        let mut root = Vec3::new(f32::NAN, 1.0, 2.0);
        let mut short_rot = vec![sentinel_q; sk.len() - 1];
        let mut g = Globals::default();
        let sentinel_pos = Vec3::new(3.0, 4.0, 5.0);
        g.pos.push(sentinel_pos);

        let mut warper = MotionWarper::default();
        warper.push_target(WarpTarget::new(
            WarpLimb::LeftFoot,
            Vec3::new(0.0, 0.2, 0.1),
            WarpWindow::new(0.0, 0.5, 1.0),
        ));

        let report = warper.apply_to_skeleton(&sk, &mut root, &mut short_rot, &mut g, 0.5);
        assert_eq!(report, WarpReport::default());
        assert!(root.x.is_nan() && root.y == 1.0 && root.z == 2.0);
        assert!(short_rot[0].x.is_nan() && short_rot[0].y == 2.0);
        assert_eq!(g.pos, vec![sentinel_pos]);

        // Truncated skeleton metadata also exits before mutating inputs.
        let mut bad_sk = sk.clone();
        bad_sk.parents.pop();
        let mut full_rot = vec![sentinel_q; sk.len()];
        let report_p = warper.apply_to_skeleton(&bad_sk, &mut root, &mut full_rot, &mut g, 0.5);
        assert_eq!(report_p, WarpReport::default());
        assert!(full_rot[0].x.is_nan() && full_rot[0].y == 2.0);

        let mut bad_sk_off = sk;
        bad_sk_off.offsets.pop();
        let report_o = warper.apply_to_skeleton(&bad_sk_off, &mut root, &mut full_rot, &mut g, 0.5);
        assert_eq!(report_o, WarpReport::default());
        assert!(full_rot[0].x.is_nan() && full_rot[0].y == 2.0);
    }
}
