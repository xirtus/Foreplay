//! Godot 4 `SkeletonModifier3D` Stack, BoneAttachment3D, LookAtModifier3D,
//! XPBD Verlet `SpringBoneSimulator3D`, `PhysicalBoneSimulator3D` Ragdoll Blender,
//! and Root-Motion / Extended `AnimationTree` Nodes (`foreplay-core::skeleton_modifiers`).
//!
//! Licensed under `MPL-2.0`.

use crate::ForeplayTransform3D;
use crate::anim_tree::{
    AnimationNodeAnimation, AnimationNodeBlend2, AnimationNodeBlendSpace1D,
    AnimationNodeBlendSpace2D, AnimationNodeOneShot, AnimationTreeNode, Skeleton3D,
};
use crate::animation::{
    AnimationClip, AnimationNodeStateMachine, AnimationTrack, Keyframe, LoopMode,
};
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_ir::IrValue;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

// ============================================================================
// SkeletonModifier3D Trait & Stack
// ============================================================================

/// Godot 4 `SkeletonModifier3D` base contract applied atop [`Skeleton3D`] poses.
///
/// Mirrors `SkeletonModifier3D` (`scene/3d/skeleton_modifier_3d.cpp`).
pub trait SkeletonModifier3D: std::fmt::Debug + Send + Sync {
    fn is_active(&self) -> bool;
    fn influence(&self) -> f32;
    fn apply(&mut self, skeleton: &mut Skeleton3D, dt: f32);
}

/// Ordered pipeline of [`SkeletonModifier3D`] stages evaluated sequentially on a [`Skeleton3D`].
#[derive(Debug, Default)]
pub struct SkeletonModifierStack {
    modifiers: Vec<Box<dyn SkeletonModifier3D>>,
}

impl SkeletonModifierStack {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push<M: SkeletonModifier3D + 'static>(&mut self, modifier: M) {
        self.modifiers.push(Box::new(modifier));
    }

    pub fn len(&self) -> usize {
        self.modifiers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modifiers.is_empty()
    }

    /// Evaluates base global poses and executes every active modifier in stack order.
    pub fn evaluate(&mut self, skeleton: &mut Skeleton3D, dt: f32) {
        skeleton.evaluate_global_poses();
        for modifier in &mut self.modifiers {
            if modifier.is_active() && modifier.influence() > 0.0 {
                modifier.apply(skeleton, dt);
            }
        }
    }
}

// ============================================================================
// BoneAttachment3D
// ============================================================================

/// Socket/transform follower bound to a bone in [`Skeleton3D`] (or overriding it).
///
/// Mirrors `BoneAttachment3D` (`scene/3d/bone_attachment_3d.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct BoneAttachment3D {
    pub bone_name: String,
    pub bone_idx: Option<usize>,
    pub use_external_skeleton: bool,
    pub override_pose: bool,
    pub local_offset: Mat4,
}

impl Default for BoneAttachment3D {
    fn default() -> Self {
        Self {
            bone_name: String::new(),
            bone_idx: None,
            use_external_skeleton: false,
            override_pose: false,
            local_offset: Mat4::IDENTITY,
        }
    }
}

impl BoneAttachment3D {
    pub fn new(bone_name: impl Into<String>) -> Self {
        Self {
            bone_name: bone_name.into(),
            ..Self::default()
        }
    }

    pub fn with_offset(mut self, local_offset: Mat4) -> Self {
        self.local_offset = local_offset;
        self
    }

    pub fn resolve_bone(&mut self, skeleton: &Skeleton3D) -> Option<usize> {
        resolve_bone_cached(&self.bone_name, &mut self.bone_idx, skeleton)
    }

    /// Computes world transform of the attached object (`skeleton_world * bone.global_pose * local_offset`).
    pub fn compute_world_transform(
        &mut self,
        skeleton: &mut Skeleton3D,
        skeleton_world: Mat4,
    ) -> Option<Mat4> {
        skeleton.evaluate_global_poses();
        let idx = self.resolve_bone(skeleton)?;
        Some(skeleton_world * skeleton.bones[idx].global_pose * self.local_offset)
    }

    /// When `override_pose` is true, drives the target bone's `pose_local` from `attachment_world`.
    pub fn apply_override_pose(
        &mut self,
        skeleton: &mut Skeleton3D,
        attachment_world: Mat4,
        skeleton_world: Mat4,
    ) -> bool {
        if !self.override_pose {
            return false;
        }
        skeleton.evaluate_global_poses();
        let Some(idx) = self.resolve_bone(skeleton) else {
            return false;
        };
        let target_skel_global =
            skeleton_world.inverse() * attachment_world * self.local_offset.inverse();
        write_bone_global_pose(skeleton, idx, target_skel_global);
        true
    }
}

fn resolve_bone_cached(
    bone_name: &str,
    bone_idx: &mut Option<usize>,
    skeleton: &Skeleton3D,
) -> Option<usize> {
    if let Some(idx) = *bone_idx
        && idx < skeleton.bones.len()
        && (bone_name.is_empty() || skeleton.bones[idx].name == bone_name)
    {
        return Some(idx);
    }
    let found = skeleton.find_bone(bone_name);
    *bone_idx = found;
    found
}

fn write_bone_global_pose_deferred(
    skeleton: &mut Skeleton3D,
    idx: usize,
    target_global: Mat4,
    evaluate_all: bool,
) {
    let parent_global = skeleton.bones[idx]
        .parent_idx
        .and_then(|p| skeleton.bones.get(p))
        .map_or(Mat4::IDENTITY, |b| b.global_pose);
    let local_total = parent_global.inverse() * target_global;
    skeleton.bones[idx].pose_local = skeleton.bones[idx].rest_local.inverse() * local_total;
    skeleton.bones[idx].global_pose = target_global;
    if evaluate_all {
        skeleton.evaluate_global_poses();
    }
}

fn write_bone_global_pose(skeleton: &mut Skeleton3D, idx: usize, target_global: Mat4) {
    write_bone_global_pose_deferred(skeleton, idx, target_global, true);
}

// ============================================================================
// LookAtModifier3D
// ============================================================================

/// Bone forward alignment axis enum matching Godot's `SkeletonModifier3D::BoneAxis`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum BoneAxis {
    PosX,
    NegX,
    PosY,
    NegY,
    #[default]
    PosZ,
    NegZ,
}

impl BoneAxis {
    #[inline]
    pub const fn as_vec3(self) -> Vec3 {
        match self {
            Self::PosX => Vec3::X,
            Self::NegX => Vec3::NEG_X,
            Self::PosY => Vec3::Y,
            Self::NegY => Vec3::NEG_Y,
            Self::PosZ => Vec3::Z,
            Self::NegZ => Vec3::NEG_Z,
        }
    }
}

/// Procedural bone aim modifier with axis alignment, angular cone clamping,
/// secondary-axis damping, and transition smoothing.
///
/// Mirrors `LookAtModifier3D` (`scene/3d/look_at_modifier_3d.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct LookAtModifier3D {
    pub active: bool,
    pub influence: f32,
    pub bone_name: String,
    pub bone_idx: Option<usize>,
    /// Target position expressed in skeleton space.
    pub target_position: Vec3,
    pub forward_axis: BoneAxis,
    pub primary_rotation_axis: Vec3,
    pub use_secondary_rotation: bool,
    pub origin_offset: Vec3,
    pub use_angle_limitation: bool,
    pub primary_limit_angle: f32,
    pub secondary_limit_angle: f32,
    pub damp_threshold: f32,
    /// Optional symmetric cone half-angle clamp (radians) around rest forward vector.
    pub cone_limit_angle: Option<f32>,
    /// Smooth interpolation duration (seconds) when aiming (`0.0` = instant).
    pub duration: f32,
    smoothed_delta_rot: Quat,
}

impl Default for LookAtModifier3D {
    fn default() -> Self {
        Self {
            active: true,
            influence: 1.0,
            bone_name: String::new(),
            bone_idx: None,
            target_position: Vec3::Z,
            forward_axis: BoneAxis::PosZ,
            primary_rotation_axis: Vec3::Y,
            use_secondary_rotation: true,
            origin_offset: Vec3::ZERO,
            use_angle_limitation: false,
            primary_limit_angle: std::f32::consts::FRAC_PI_2,
            secondary_limit_angle: std::f32::consts::FRAC_PI_3,
            damp_threshold: 0.2,
            cone_limit_angle: None,
            duration: 0.0,
            smoothed_delta_rot: Quat::IDENTITY,
        }
    }
}

impl LookAtModifier3D {
    pub fn new(bone_name: impl Into<String>) -> Self {
        Self {
            bone_name: bone_name.into(),
            ..Self::default()
        }
    }

    pub fn set_target_world(&mut self, world_pos: Vec3, skeleton_world: Mat4) {
        self.target_position = skeleton_world.inverse().transform_point3(world_pos);
    }

    fn resolve_bone(&mut self, skeleton: &Skeleton3D) -> Option<usize> {
        resolve_bone_cached(&self.bone_name, &mut self.bone_idx, skeleton)
    }
}

impl SkeletonModifier3D for LookAtModifier3D {
    fn is_active(&self) -> bool {
        self.active
    }

    fn influence(&self) -> f32 {
        self.influence
    }

    fn apply(&mut self, skeleton: &mut Skeleton3D, dt: f32) {
        if !self.active {
            return;
        }
        let inf = self.influence.clamp(0.0, 1.0);
        if inf <= 0.0 {
            return;
        }
        skeleton.evaluate_global_poses();
        let Some(idx) = self.resolve_bone(skeleton) else {
            return;
        };

        let parent_global = skeleton.bones[idx]
            .parent_idx
            .and_then(|p| skeleton.bones.get(p))
            .map_or(Mat4::IDENTITY, |b| b.global_pose);

        let base_local = skeleton.bones[idx].rest_local * skeleton.bones[idx].pose_local;
        let base_global = parent_global * base_local;
        let (base_scale, base_rot, base_trans) = base_global.to_scale_rotation_translation();

        let origin = base_trans + base_rot * self.origin_offset;
        let to_target = (self.target_position - origin).normalize_or_zero();
        if to_target.length_squared() < 1e-8 {
            return;
        }

        let local_fwd = self.forward_axis.as_vec3();
        let ref_fwd = (base_rot * local_fwd).normalize_or(Vec3::Z);

        let mut desired_dir = to_target;
        if !self.use_secondary_rotation {
            let up_axis = (base_rot * self.primary_rotation_axis.normalize_or(Vec3::Y)).normalize();
            let projected = desired_dir - up_axis * desired_dir.dot(up_axis);
            if projected.length_squared() > 1e-6 {
                desired_dir = projected.normalize();
            }
        }

        // Cone angle limitation with soft damping near edge
        let max_cone = if let Some(cone) = self.cone_limit_angle {
            Some(cone.clamp(0.0, std::f32::consts::PI))
        } else if self.use_angle_limitation {
            Some(
                self.primary_limit_angle
                    .max(self.secondary_limit_angle)
                    .clamp(0.0, std::f32::consts::PI),
            )
        } else {
            None
        };

        if let Some(limit) = max_cone {
            let dot = ref_fwd.dot(desired_dir).clamp(-1.0, 1.0);
            let angle = dot.acos();
            let damp_start = (limit * (1.0 - self.damp_threshold.clamp(0.0, 0.99))).max(1e-4);
            let clamped_angle = if angle > limit {
                limit
            } else if angle > damp_start && self.damp_threshold > 1e-4 {
                let excess = (angle - damp_start) / (limit - damp_start).max(1e-4);
                damp_start + (limit - damp_start) * (1.0 - (1.0 - excess).powi(2))
            } else {
                angle
            };

            if (clamped_angle - angle).abs() > 1e-5 {
                let axis = ref_fwd.cross(desired_dir);
                let unit_axis = if axis.length_squared() > 1e-8 {
                    axis.normalize()
                } else {
                    (base_rot * self.primary_rotation_axis.normalize_or(Vec3::Y)).normalize()
                };
                desired_dir =
                    (Quat::from_axis_angle(unit_axis, clamped_angle) * ref_fwd).normalize();
            }
        }

        let delta_world = safe_rotation_arc(
            ref_fwd,
            desired_dir,
            (base_rot * self.primary_rotation_axis.normalize_or(Vec3::Y)).normalize(),
        );
        let alpha = if self.duration > 1e-4 {
            (dt / self.duration).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.smoothed_delta_rot = self.smoothed_delta_rot.slerp(delta_world, alpha);

        let target_global_rot = (self.smoothed_delta_rot * base_rot).normalize();
        let blended_global_rot = base_rot.slerp(target_global_rot, inf);
        let target_global =
            Mat4::from_scale_rotation_translation(base_scale, blended_global_rot, base_trans);
        write_bone_global_pose(skeleton, idx, target_global);
    }
}

fn safe_rotation_arc(from: Vec3, to: Vec3, fallback_axis: Vec3) -> Quat {
    let f = from.normalize_or(Vec3::Z);
    let t = to.normalize_or(Vec3::Z);
    let dot = f.dot(t).clamp(-1.0, 1.0);
    if dot < -0.9999 {
        let axis = if fallback_axis.cross(f).length_squared() > 1e-6 {
            fallback_axis.normalize()
        } else {
            f.any_orthonormal_vector()
        };
        Quat::from_axis_angle(axis, std::f32::consts::PI)
    } else {
        Quat::from_rotation_arc(f, t)
    }
}

// ============================================================================
// SpringBoneSimulator3D (XPBD Verlet + Capsule Collider Deflection)
// ============================================================================

/// Collision volume attached to a skeleton bone or world space for [`SpringBoneSimulator3D`].
///
/// Mirrors `SpringBoneCollision3D` / `SpringBoneCollisionCapsule3D` (`scene/3d/spring_bone_collision_3d.cpp`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum SpringCollider3D {
    Sphere {
        bone_idx: Option<usize>,
        offset: Vec3,
        radius: f32,
    },
    Capsule {
        bone_idx: Option<usize>,
        start_offset: Vec3,
        end_offset: Vec3,
        radius: f32,
    },
    Plane {
        bone_idx: Option<usize>,
        point: Vec3,
        normal: Vec3,
    },
}

/// Per-joint XPBD Verlet spring tuning parameters.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SpringBoneJointConfig {
    /// Stiffness in `[0.0, 1.0]` pulling the bone back toward its animated rest pose.
    pub stiffness: f32,
    /// Velocity damping `[0.0, 1.0]`.
    pub drag: f32,
    /// Gravity scalar in m/s^2.
    pub gravity: f32,
    /// Gravity direction in skeleton space.
    pub gravity_direction: Vec3,
    /// Joint collision radius in meters.
    pub radius: f32,
    /// Optional cone limit around rest direction (radians).
    pub cone_limit_rad: Option<f32>,
}

impl Default for SpringBoneJointConfig {
    fn default() -> Self {
        Self {
            stiffness: 0.45,
            drag: 0.12,
            gravity: 9.81,
            gravity_direction: Vec3::NEG_Y,
            radius: 0.05,
            cone_limit_rad: None,
        }
    }
}

/// Configuration for a chain of simulated spring bones (hair, cape, antenna, tail).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SpringChainConfig {
    pub bone_indices: Vec<usize>,
    pub extend_end_bone: bool,
    pub end_bone_length: f32,
    pub joints: Vec<SpringBoneJointConfig>,
}

impl SpringChainConfig {
    pub fn new(bone_indices: Vec<usize>, default_joint: SpringBoneJointConfig) -> Self {
        let len = bone_indices.len();
        Self {
            bone_indices,
            extend_end_bone: true,
            end_bone_length: 0.25,
            joints: vec![default_joint; len],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct SpringParticle {
    pos: Vec3,
    prev_pos: Vec3,
    rest_length: f32,
    rest_local_dir: Vec3,
    initialized: bool,
}

/// Godot 4.4 `SpringBoneSimulator3D` implemented with unconditional-stability XPBD Verlet
/// integration, exact segment-length projection, cone clamping, and capsule/sphere/plane deflection.
///
/// Mirrors `SpringBoneSimulator3D` (`scene/3d/spring_bone_simulator_3d.cpp`).
#[derive(Clone, Debug, Default)]
pub struct SpringBoneSimulator3D {
    pub active: bool,
    pub influence: f32,
    pub substeps: usize,
    pub external_force: Vec3,
    pub chains: Vec<SpringChainConfig>,
    pub colliders: Vec<SpringCollider3D>,
    particles: Vec<Vec<SpringParticle>>,
    scratch_colliders: Vec<ResolvedCollider>,
    scratch_anim_globals: Vec<Mat4>,
}

impl SpringBoneSimulator3D {
    pub fn new() -> Self {
        Self {
            active: true,
            influence: 1.0,
            substeps: 4,
            external_force: Vec3::ZERO,
            chains: Vec::new(),
            colliders: Vec::new(),
            particles: Vec::new(),
            scratch_colliders: Vec::new(),
            scratch_anim_globals: Vec::new(),
        }
    }

    pub fn add_chain(&mut self, chain: SpringChainConfig) {
        self.chains.push(chain);
        self.particles.push(Vec::new());
    }

    pub fn add_collider(&mut self, collider: SpringCollider3D) {
        self.colliders.push(collider);
    }

    pub fn reset_simulation(&mut self) {
        for p in &mut self.particles {
            p.clear();
        }
    }

    /// Reads simulated particle tip positions for inspection/debugging.
    pub fn chain_positions(&self, chain_idx: usize) -> Option<Vec<Vec3>> {
        self.particles
            .get(chain_idx)
            .map(|ps| ps.iter().map(|p| p.pos).collect())
    }
}

impl SkeletonModifier3D for SpringBoneSimulator3D {
    fn is_active(&self) -> bool {
        self.active
    }

    fn influence(&self) -> f32 {
        self.influence
    }

    fn apply(&mut self, skeleton: &mut Skeleton3D, dt: f32) {
        if !self.active || dt <= 1e-6 {
            return;
        }
        let inf = self.influence.clamp(0.0, 1.0);
        if inf <= 0.0 {
            return;
        }

        skeleton.evaluate_global_poses();
        let substeps = self.substeps.clamp(1, 16);
        let sub_dt = dt / substeps as f32;

        // Pre-resolve collider world geometry in skeleton space using reusable scratch
        self.scratch_colliders.clear();
        for &c in &self.colliders {
            self.scratch_colliders.push(resolve_collider(c, skeleton));
        }

        if self.particles.len() != self.chains.len() {
            self.particles.resize_with(self.chains.len(), Vec::new);
        }

        for (ci, chain) in self.chains.iter().enumerate() {
            if chain.bone_indices.is_empty() {
                continue;
            }
            let expected_len = chain.bone_indices.len() + usize::from(chain.extend_end_bone);
            let ps = &mut self.particles[ci];

            // Lazy initialize particle positions from current skeleton global poses
            if ps.len() != expected_len || !ps.first().is_some_and(|p| p.initialized) {
                ps.clear();
                for (k, &bidx) in chain.bone_indices.iter().enumerate() {
                    let pos = skeleton.bones[bidx].global_pose.w_axis.truncate();
                    let (rest_length, rest_local_dir) = if k == 0 {
                        (0.0, Vec3::NEG_Y)
                    } else {
                        let prev_idx = chain.bone_indices[k - 1];
                        let prev_pos = skeleton.bones[prev_idx].global_pose.w_axis.truncate();
                        let (_, prev_rot, _) = skeleton.bones[prev_idx]
                            .global_pose
                            .to_scale_rotation_translation();
                        let diff = pos - prev_pos;
                        let len = diff.length().max(1e-4);
                        let local_dir =
                            (prev_rot.inverse() * (diff / len)).normalize_or(Vec3::NEG_Y);
                        (len, local_dir)
                    };
                    ps.push(SpringParticle {
                        pos,
                        prev_pos: pos,
                        rest_length,
                        rest_local_dir,
                        initialized: true,
                    });
                }
                if chain.extend_end_bone {
                    let last_idx = *chain.bone_indices.last().unwrap();
                    let (_, last_rot, last_pos) = skeleton.bones[last_idx]
                        .global_pose
                        .to_scale_rotation_translation();
                    let dir = ps
                        .last()
                        .map_or(Vec3::NEG_Y, |p| p.rest_local_dir)
                        .normalize_or(Vec3::NEG_Y);
                    let len = chain.end_bone_length.max(1e-3);
                    let tip = last_pos + (last_rot * dir) * len;
                    ps.push(SpringParticle {
                        pos: tip,
                        prev_pos: tip,
                        rest_length: len,
                        rest_local_dir: dir,
                        initialized: true,
                    });
                }
            }

            // Capture animated rest transforms for each bone in chain into reusable scratch
            self.scratch_anim_globals.clear();
            for &idx in &chain.bone_indices {
                self.scratch_anim_globals
                    .push(skeleton.bones[idx].global_pose);
            }

            for _step in 0..substeps {
                // Anchor root particle to animated root position
                let root_pos = self.scratch_anim_globals[0].w_axis.truncate();
                ps[0].prev_pos = ps[0].pos;
                ps[0].pos = root_pos;

                let (_, mut parent_rot, _) =
                    self.scratch_anim_globals[0].to_scale_rotation_translation();

                for k in 1..ps.len() {
                    let joint_cfg = chain.joints.get(k - 1).copied().unwrap_or_default();

                    let p = ps[k];
                    let parent_pos = ps[k - 1].pos;
                    let drag = joint_cfg.drag.clamp(0.0, 0.99);
                    let vel = (p.pos - p.prev_pos) * (1.0 - drag);

                    let grav_acc = joint_cfg.gravity_direction.normalize_or(Vec3::NEG_Y)
                        * joint_cfg.gravity
                        + self.external_force;
                    let mut next_pos = p.pos + vel + grav_acc * (sub_dt * sub_dt);

                    // XPBD stiffness restoration toward parent's oriented rest direction
                    let target_dir = (parent_rot * p.rest_local_dir).normalize_or(Vec3::NEG_Y);
                    let rest_target = parent_pos + target_dir * p.rest_length;
                    let stiff = joint_cfg.stiffness.clamp(0.0, 1.0);
                    if stiff > 0.0 {
                        // XPBD compliance parameter mapped from dimensionless [0..1] stiffness
                        let compliance = (1.0 - stiff).powi(2) * 0.05;
                        let alpha_tilde = compliance / (sub_dt * sub_dt).max(1e-8);
                        let weight = 1.0 / (1.0 + alpha_tilde);
                        next_pos += (rest_target - next_pos) * weight;
                    }

                    // Angular cone clamping
                    if let Some(cone_limit) = joint_cfg.cone_limit_rad {
                        let max_rad = cone_limit.clamp(0.0, std::f32::consts::PI);
                        let off = next_pos - parent_pos;
                        let dir = off.normalize_or(target_dir);
                        let angle = dir.dot(target_dir).clamp(-1.0, 1.0).acos();
                        if angle > max_rad {
                            let axis = target_dir.cross(dir);
                            let clamped_dir = if axis.length_squared() > 1e-8 {
                                Quat::from_axis_angle(axis.normalize(), max_rad) * target_dir
                            } else {
                                target_dir
                            };
                            next_pos = parent_pos + clamped_dir * p.rest_length;
                        }
                    }

                    // Distance constraint before & after collider deflection
                    next_pos = parent_pos
                        + (next_pos - parent_pos).normalize_or(target_dir) * p.rest_length;
                    for col in &self.scratch_colliders {
                        next_pos = col.deflect(next_pos, joint_cfg.radius.max(0.0));
                    }
                    next_pos = parent_pos
                        + (next_pos - parent_pos).normalize_or(target_dir) * p.rest_length;

                    ps[k].prev_pos = p.pos;
                    ps[k].pos = next_pos;

                    let solved_dir = (next_pos - parent_pos).normalize_or(target_dir);
                    parent_rot = (safe_rotation_arc(target_dir, solved_dir, Vec3::X) * parent_rot)
                        .normalize();
                }
            }

            // Write solved global rotations back into `Skeleton3D`
            let mut any_written = false;
            for (k, &bidx) in chain.bone_indices.iter().enumerate() {
                if k + 1 >= ps.len() {
                    break;
                }
                let p0 = ps[k].pos;
                let p1 = ps[k + 1].pos;
                let rest_dir_local = ps[k + 1].rest_local_dir;

                let (anim_scale, anim_rot, anim_pos) =
                    self.scratch_anim_globals[k].to_scale_rotation_translation();
                let anim_aim = (anim_rot * rest_dir_local).normalize_or(Vec3::NEG_Y);
                let sim_aim = (p1 - p0).normalize_or(anim_aim);
                let delta = safe_rotation_arc(anim_aim, sim_aim, Vec3::X);
                let sim_rot = (delta * anim_rot).normalize();
                let blended_rot = anim_rot.slerp(sim_rot, inf);
                let blended_pos = anim_pos.lerp(p0, inf);

                let target_global =
                    Mat4::from_scale_rotation_translation(anim_scale, blended_rot, blended_pos);
                let need_eval = chain
                    .bone_indices
                    .get(k + 1)
                    .is_some_and(|&next| skeleton.bones[next].parent_idx != Some(bidx));
                write_bone_global_pose_deferred(skeleton, bidx, target_global, need_eval);
                any_written = true;
            }
            if any_written {
                skeleton.evaluate_global_poses();
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum ResolvedCollider {
    Sphere { center: Vec3, radius: f32 },
    Capsule { a: Vec3, b: Vec3, radius: f32 },
    Plane { point: Vec3, normal: Vec3 },
}

#[inline]
fn deflect_point_sphere(pos: Vec3, center: Vec3, min_d: f32) -> Vec3 {
    let diff = pos - center;
    let d2 = diff.length_squared();
    if d2 < min_d * min_d {
        let n = if d2 > 1e-10 {
            diff / d2.sqrt()
        } else {
            Vec3::Y
        };
        center + n * min_d
    } else {
        pos
    }
}

impl ResolvedCollider {
    fn deflect(&self, pos: Vec3, particle_radius: f32) -> Vec3 {
        match *self {
            Self::Sphere { center, radius } => {
                deflect_point_sphere(pos, center, radius + particle_radius)
            }
            Self::Capsule { a, b, radius } => {
                let ab = b - a;
                let len_sq = ab.length_squared();
                let t = if len_sq > 1e-8 {
                    ((pos - a).dot(ab) / len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                deflect_point_sphere(pos, a + ab * t, radius + particle_radius)
            }
            Self::Plane { point, normal } => {
                let n = normal.normalize_or(Vec3::Y);
                let signed = (pos - point).dot(n);
                if signed < particle_radius {
                    pos + n * (particle_radius - signed)
                } else {
                    pos
                }
            }
        }
    }
}

fn resolve_collider(c: SpringCollider3D, skeleton: &Skeleton3D) -> ResolvedCollider {
    let xform = |idx: Option<usize>| -> Mat4 {
        idx.and_then(|i| skeleton.bones.get(i))
            .map_or(Mat4::IDENTITY, |b| b.global_pose)
    };
    match c {
        SpringCollider3D::Sphere {
            bone_idx,
            offset,
            radius,
        } => ResolvedCollider::Sphere {
            center: xform(bone_idx).transform_point3(offset),
            radius: radius.max(0.0),
        },
        SpringCollider3D::Capsule {
            bone_idx,
            start_offset,
            end_offset,
            radius,
        } => {
            let m = xform(bone_idx);
            ResolvedCollider::Capsule {
                a: m.transform_point3(start_offset),
                b: m.transform_point3(end_offset),
                radius: radius.max(0.0),
            }
        }
        SpringCollider3D::Plane {
            bone_idx,
            point,
            normal,
        } => {
            let m = xform(bone_idx);
            ResolvedCollider::Plane {
                point: m.transform_point3(point),
                normal: m.transform_vector3(normal).normalize_or(Vec3::Y),
            }
        }
    }
}

// ============================================================================
// PhysicalBoneSimulator3D (Ragdoll-to-Animation Pose Blender)
// ============================================================================

/// Configuration for a physics-driven ragdoll bone managed by [`PhysicalBoneSimulator3D`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct PhysicalBoneEntry {
    pub bone_idx: usize,
    pub bone_name: String,
    pub body_offset: Mat4,
    pub blend_weight: f32,
    pub active: bool,
}

impl PhysicalBoneEntry {
    pub fn new(bone_idx: usize, bone_name: impl Into<String>) -> Self {
        Self {
            bone_idx,
            bone_name: bone_name.into(),
            body_offset: Mat4::IDENTITY,
            blend_weight: 1.0,
            active: true,
        }
    }
}

/// Blends simulated physics rigid-body ragdoll transforms smoothly with animated [`Skeleton3D`] poses.
///
/// Mirrors `PhysicalBoneSimulator3D` (`scene/3d/physics/physical_bone_simulator_3d.cpp`).
#[derive(Clone, PartialEq, Debug, Default)]
pub struct PhysicalBoneSimulator3D {
    pub active: bool,
    /// Global ragdoll blend factor `[0.0, 1.0]` (`0.0` = pure animation, `1.0` = full ragdoll).
    pub influence: f32,
    pub entries: Vec<PhysicalBoneEntry>,
    pub simulated_globals: BTreeMap<usize, Mat4>,
    pub linear_velocities: BTreeMap<usize, Vec3>,
    scratch_order: Vec<usize>,
}

impl PhysicalBoneSimulator3D {
    pub fn new() -> Self {
        Self {
            active: false,
            influence: 1.0,
            entries: Vec::new(),
            simulated_globals: BTreeMap::new(),
            linear_velocities: BTreeMap::new(),
            scratch_order: Vec::new(),
        }
    }

    pub fn add_physical_bone(&mut self, entry: PhysicalBoneEntry) {
        self.entries.push(entry);
    }

    /// Snapshots current animated bone poses as initial ragdoll transforms and starts simulation.
    pub fn start_simulation(&mut self, skeleton: &mut Skeleton3D) {
        skeleton.evaluate_global_poses();
        self.active = true;
        for entry in &self.entries {
            if let Some(b) = skeleton.bones.get(entry.bone_idx) {
                self.simulated_globals
                    .insert(entry.bone_idx, b.global_pose * entry.body_offset);
                self.linear_velocities
                    .entry(entry.bone_idx)
                    .or_insert(Vec3::ZERO);
            }
        }
    }

    pub fn stop_simulation(&mut self) {
        self.active = false;
    }

    /// Feeds an external rigid-body global transform (e.g., from `RapierSpace3D`) for `bone_idx`.
    pub fn set_simulated_body_global(&mut self, bone_idx: usize, body_global: Mat4) {
        self.simulated_globals.insert(bone_idx, body_global);
    }

    /// Optional pure-core kinematic ragdoll step (for headless tests or lightweight hit-reactions).
    pub fn step_kinematic_ragdoll(&mut self, skeleton: &Skeleton3D, dt: f32, gravity: Vec3) {
        if !self.active || dt <= 1e-6 {
            return;
        }
        for entry in &self.entries {
            if !entry.active {
                continue;
            }
            let Some(cur) = self.simulated_globals.get(&entry.bone_idx).copied() else {
                continue;
            };
            let (scale, rot, mut pos) = cur.to_scale_rotation_translation();
            let vel = self
                .linear_velocities
                .entry(entry.bone_idx)
                .or_insert(Vec3::ZERO);
            *vel += gravity * dt;
            pos += *vel * dt;

            // Enforce distance constraint to parent bone if parent is also present
            if let Some(parent_idx) = skeleton
                .bones
                .get(entry.bone_idx)
                .and_then(|b| b.parent_idx)
            {
                let parent_pos = self
                    .simulated_globals
                    .get(&parent_idx)
                    .map(|m| m.w_axis.truncate())
                    .or_else(|| {
                        skeleton
                            .bones
                            .get(parent_idx)
                            .map(|b| b.global_pose.w_axis.truncate())
                    });
                if let Some(ppos) = parent_pos {
                    let rest_len = skeleton.bones[entry.bone_idx]
                        .rest_local
                        .w_axis
                        .truncate()
                        .length()
                        .max(1e-4);
                    let diff = pos - ppos;
                    let d = diff.length();
                    if d > 1e-5 {
                        let corrected = ppos + (diff / d) * rest_len;
                        *vel += (corrected - pos) / dt;
                        pos = corrected;
                    }
                }
            }

            self.simulated_globals.insert(
                entry.bone_idx,
                Mat4::from_scale_rotation_translation(scale, rot, pos),
            );
        }
    }
}

impl SkeletonModifier3D for PhysicalBoneSimulator3D {
    fn is_active(&self) -> bool {
        self.active
    }

    fn influence(&self) -> f32 {
        self.influence
    }

    fn apply(&mut self, skeleton: &mut Skeleton3D, _dt: f32) {
        if !self.active {
            return;
        }
        let global_inf = self.influence.clamp(0.0, 1.0);
        if global_inf <= 0.0 {
            return;
        }
        skeleton.evaluate_global_poses();

        // Process in bone index order (parents before children) without cloning `String`s
        self.scratch_order.clear();
        self.scratch_order.extend(0..self.entries.len());
        let entries = &self.entries;
        self.scratch_order
            .sort_unstable_by_key(|&i| entries[i].bone_idx);

        for &entry_idx in &self.scratch_order {
            let entry = &self.entries[entry_idx];
            if !entry.active || entry.bone_idx >= skeleton.bones.len() {
                continue;
            }
            let w = (global_inf * entry.blend_weight).clamp(0.0, 1.0);
            if w <= 0.0 {
                continue;
            }
            let Some(&sim_body) = self.simulated_globals.get(&entry.bone_idx) else {
                continue;
            };
            let sim_bone_global = sim_body * entry.body_offset.inverse();

            let anim_global = skeleton.bones[entry.bone_idx].global_pose;
            let (as_, ar, at) = anim_global.to_scale_rotation_translation();
            let (_, sr, st) = sim_bone_global.to_scale_rotation_translation();

            let blended_global =
                Mat4::from_scale_rotation_translation(as_, ar.slerp(sr, w), at.lerp(st, w));
            write_bone_global_pose(skeleton, entry.bone_idx, blended_global);
        }
    }
}

// ============================================================================
// Extended AnimationTree Nodes (Add2 / Sub2 / Transition / TimeScale) & Root Motion
// ============================================================================

/// Additive blend node (`A + amount * B`) matching Godot's `AnimationNodeAdd2`.
#[derive(Clone, PartialEq, Debug)]
pub struct AnimationNodeAdd2 {
    pub input_a: Box<AnimGraphNode>,
    pub input_b: Box<AnimGraphNode>,
    pub add_amount: f32,
    pub filter_enabled: bool,
    pub filtered_bones: BTreeSet<String>,
}

impl AnimationNodeAdd2 {
    pub fn new(input_a: AnimGraphNode, input_b: AnimGraphNode, add_amount: f32) -> Self {
        Self {
            input_a: Box::new(input_a),
            input_b: Box::new(input_b),
            add_amount,
            filter_enabled: false,
            filtered_bones: BTreeSet::new(),
        }
    }

    pub fn with_filter(mut self, bones: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.filter_enabled = true;
        self.filtered_bones = bones.into_iter().map(Into::into).collect();
        self
    }

    pub fn additive_weight_for_bone(&self, bone_name: &str) -> f32 {
        if !self.filter_enabled || self.filtered_bones.contains(bone_name) {
            self.add_amount.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Subtractive delta node (`A - amount * B`) matching Godot's `AnimationNodeSub2`.
#[derive(Clone, PartialEq, Debug)]
pub struct AnimationNodeSub2 {
    pub input_a: Box<AnimGraphNode>,
    pub input_b: Box<AnimGraphNode>,
    pub sub_amount: f32,
    pub filter_enabled: bool,
    pub filtered_bones: BTreeSet<String>,
}

impl AnimationNodeSub2 {
    pub fn new(input_a: AnimGraphNode, input_b: AnimGraphNode, sub_amount: f32) -> Self {
        Self {
            input_a: Box::new(input_a),
            input_b: Box::new(input_b),
            sub_amount,
            filter_enabled: false,
            filtered_bones: BTreeSet::new(),
        }
    }
}

/// Multi-input crossfade selector matching Godot's `AnimationNodeTransition`.
#[derive(Clone, PartialEq, Debug)]
pub struct AnimationNodeTransition {
    pub inputs: Vec<(String, AnimGraphNode)>,
    pub current_index: usize,
    pub previous_index: Option<usize>,
    pub xfade_time: f32,
    pub xfade_progress: f32,
}

impl AnimationNodeTransition {
    pub fn new(xfade_time: f32) -> Self {
        Self {
            inputs: Vec::new(),
            current_index: 0,
            previous_index: None,
            xfade_time: xfade_time.max(0.0),
            xfade_progress: 1.0,
        }
    }

    pub fn add_input(&mut self, name: impl Into<String>, node: AnimGraphNode) -> usize {
        let idx = self.inputs.len();
        self.inputs.push((name.into(), node));
        idx
    }

    pub fn transition_to(&mut self, name: &str) -> bool {
        if let Some(idx) = self.inputs.iter().position(|(n, _)| n == name) {
            if idx != self.current_index {
                self.previous_index = Some(self.current_index);
                self.current_index = idx;
                self.xfade_progress = if self.xfade_time > 0.0 { 0.0 } else { 1.0 };
            }
            true
        } else {
            false
        }
    }

    pub fn advance(&mut self, dt: f32) {
        if self.xfade_progress < 1.0 {
            self.xfade_progress = (self.xfade_progress + dt / self.xfade_time.max(1e-4)).min(1.0);
            if self.xfade_progress >= 1.0 {
                self.previous_index = None;
            }
        }
    }
}

/// Time-dilation node matching Godot's `AnimationNodeTimeScale`.
#[derive(Clone, PartialEq, Debug)]
pub struct AnimationNodeTimeScale {
    pub input: Box<AnimGraphNode>,
    pub scale: f32,
}

impl AnimationNodeTimeScale {
    pub fn new(input: AnimGraphNode, scale: f32) -> Self {
        Self {
            input: Box::new(input),
            scale,
        }
    }
}

/// Extended composable graph wrapping [`AnimationTreeNode`] plus `Add2`/`Sub2`/`Transition`/`TimeScale`.
#[derive(Clone, PartialEq, Debug)]
pub enum AnimGraphNode {
    Base(AnimationTreeNode),
    Add2(AnimationNodeAdd2),
    Sub2(AnimationNodeSub2),
    Transition(AnimationNodeTransition),
    TimeScale(AnimationNodeTimeScale),
}

impl From<AnimationTreeNode> for AnimGraphNode {
    fn from(node: AnimationTreeNode) -> Self {
        Self::Base(node)
    }
}

/// Extracted root motion transform increment over a single tick `[prev_time, curr_time]`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct RootMotionDelta {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for RootMotionDelta {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl RootMotionDelta {
    pub fn lerp(self, rhs: Self, weight: f32) -> Self {
        let w = weight.clamp(0.0, 1.0);
        Self {
            translation: self.translation.lerp(rhs.translation, w),
            rotation: self.rotation.slerp(rhs.rotation, w).normalize(),
            scale: self.scale.lerp(rhs.scale, w),
        }
    }

    pub fn scaled(self, weight: f32) -> Self {
        Self {
            translation: self.translation * weight,
            rotation: Quat::IDENTITY.slerp(self.rotation, weight.clamp(0.0, 1.0)),
            scale: Vec3::ONE.lerp(self.scale, weight),
        }
    }

    pub fn combine_additive(self, rhs: Self, weight: f32) -> Self {
        let w = weight.clamp(0.0, 1.0);
        Self {
            translation: self.translation + rhs.translation * w,
            rotation: (self.rotation * Quat::IDENTITY.slerp(rhs.rotation, w)).normalize(),
            scale: self.scale * Vec3::ONE.lerp(rhs.scale, w),
        }
    }
}

/// Evaluates clip weights & accumulates root-motion delta for an [`AnimGraphNode`] tree.
impl AnimGraphNode {
    pub fn evaluate_weights(&self, param1d: f32, param2d: [f32; 2]) -> Vec<(String, f32)> {
        match self {
            Self::Base(b) => b.evaluate_weights(param1d, param2d),
            Self::Add2(add) => {
                let mut res = add.input_a.evaluate_weights(param1d, param2d);
                let wb = add.input_b.evaluate_weights(param1d, param2d);
                let factor = add.add_amount.clamp(0.0, 1.0);
                for (name, w) in wb {
                    res.push((name, w * factor));
                }
                res
            }
            Self::Sub2(sub) => {
                let mut res = sub.input_a.evaluate_weights(param1d, param2d);
                let wb = sub.input_b.evaluate_weights(param1d, param2d);
                let factor = sub.sub_amount.clamp(0.0, 1.0);
                for (name, w) in wb {
                    res.push((name, -w * factor));
                }
                res
            }
            Self::Transition(tr) => {
                let mut res = Vec::new();
                if let Some(prev) = tr.previous_index
                    && let Some((_, node)) = tr.inputs.get(prev)
                {
                    let pw = 1.0 - tr.xfade_progress;
                    for (n, w) in node.evaluate_weights(param1d, param2d) {
                        res.push((n, w * pw));
                    }
                }
                if let Some((_, node)) = tr.inputs.get(tr.current_index) {
                    let cw = if tr.previous_index.is_some() {
                        tr.xfade_progress
                    } else {
                        1.0
                    };
                    for (n, w) in node.evaluate_weights(param1d, param2d) {
                        res.push((n, w * cw));
                    }
                }
                res
            }
            Self::TimeScale(ts) => ts.input.evaluate_weights(param1d, param2d),
        }
    }

    /// Evaluates blended root-motion delta over `dt`, respecting `TimeScale`, `Add2`, `Sub2`,
    /// `Transition`, `BlendSpace1D`/`2D`, and `StateMachine` weights.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_root_motion(
        &mut self,
        clips: &BTreeMap<String, AnimationClip>,
        root_node_path: &str,
        dt: f32,
        param1d: f32,
        param2d: [f32; 2],
        playback_times: &mut BTreeMap<String, f32>,
        sm_params: &BTreeMap<String, IrValue>,
    ) -> RootMotionDelta {
        let mut ctx = RootMotionCtx {
            clips,
            root_node_path,
            param1d,
            param2d,
            playback_times,
            sm_params,
        };
        self.evaluate_root_motion_ctx(&mut ctx, dt)
    }

    fn evaluate_root_motion_ctx(
        &mut self,
        ctx: &mut RootMotionCtx<'_>,
        dt: f32,
    ) -> RootMotionDelta {
        match self {
            Self::Base(node) => evaluate_base_node_root_motion(node, ctx, dt),
            Self::Add2(add) => {
                let a = add.input_a.evaluate_root_motion_ctx(ctx, dt);
                let b = add.input_b.evaluate_root_motion_ctx(ctx, dt);
                a.combine_additive(b, add.add_amount)
            }
            Self::Sub2(sub) => {
                let a = sub.input_a.evaluate_root_motion_ctx(ctx, dt);
                let b = sub.input_b.evaluate_root_motion_ctx(ctx, dt);
                let inv_b = RootMotionDelta {
                    translation: -b.translation,
                    rotation: b.rotation.inverse(),
                    scale: Vec3::ONE,
                };
                a.combine_additive(inv_b, sub.sub_amount)
            }
            Self::Transition(tr) => {
                tr.advance(dt);
                let mut total_t = Vec3::ZERO;
                let mut total_r = Quat::IDENTITY;
                let mut first = true;
                if let Some(prev) = tr.previous_index
                    && prev < tr.inputs.len()
                {
                    let pw = 1.0 - tr.xfade_progress;
                    let dp = tr.inputs[prev].1.evaluate_root_motion_ctx(ctx, dt);
                    total_t += dp.translation * pw;
                    total_r = Quat::IDENTITY.slerp(dp.rotation, pw);
                    first = false;
                }
                let cur_idx = tr.current_index;
                if cur_idx < tr.inputs.len() {
                    let cw = if tr.previous_index.is_some() {
                        tr.xfade_progress
                    } else {
                        1.0
                    };
                    let dc = tr.inputs[cur_idx].1.evaluate_root_motion_ctx(ctx, dt);
                    total_t += dc.translation * cw;
                    total_r = if first {
                        Quat::IDENTITY.slerp(dc.rotation, cw)
                    } else {
                        total_r.slerp(dc.rotation, cw)
                    };
                }
                RootMotionDelta {
                    translation: total_t,
                    rotation: total_r.normalize(),
                    scale: Vec3::ONE,
                }
            }
            Self::TimeScale(ts) => ts.input.evaluate_root_motion_ctx(ctx, dt * ts.scale),
        }
    }
}

struct RootMotionCtx<'a> {
    clips: &'a BTreeMap<String, AnimationClip>,
    root_node_path: &'a str,
    param1d: f32,
    param2d: [f32; 2],
    playback_times: &'a mut BTreeMap<String, f32>,
    sm_params: &'a BTreeMap<String, IrValue>,
}

fn evaluate_base_node_root_motion(
    node: &mut AnimationTreeNode,
    ctx: &mut RootMotionCtx<'_>,
    dt: f32,
) -> RootMotionDelta {
    let weights: Vec<(String, f32)> = match node {
        AnimationTreeNode::Animation(a) => {
            let prev = a.playback_time;
            a.advance(dt);
            if let Some(clip) = ctx.clips.get(&a.animation) {
                return extract_clip_root_motion_delta(
                    clip,
                    ctx.root_node_path,
                    prev,
                    a.playback_time,
                );
            }
            return RootMotionDelta::default();
        }
        AnimationTreeNode::Blend2(b) => {
            let da = evaluate_base_node_root_motion(&mut b.input_a, ctx, dt);
            let db = evaluate_base_node_root_motion(&mut b.input_b, ctx, dt);
            return da.lerp(db, b.blend_amount);
        }
        AnimationTreeNode::OneShot(os) => {
            let w_shot = os.advance(dt);
            let da = evaluate_base_node_root_motion(&mut os.base_input, ctx, dt);
            let db = evaluate_base_node_root_motion(&mut os.shot_input, ctx, dt);
            return da.lerp(db, w_shot);
        }
        AnimationTreeNode::BlendSpace1D(bs) => bs.sample(ctx.param1d),
        AnimationTreeNode::BlendSpace2D(bs) => bs.sample_barycentric(ctx.param2d),
        AnimationTreeNode::StateMachine(sm) => sm.advance(dt, ctx.sm_params),
    };

    blend_clip_weights_root_motion(
        &weights,
        ctx.clips,
        ctx.root_node_path,
        ctx.playback_times,
        dt,
    )
}

/// Extracts and blends root-motion deltas across weighted clips (e.g. from `BlendSpace1D`,
/// `BlendSpace2D`, or `AnimationNodeStateMachine::advance`).
pub fn blend_clip_weights_root_motion(
    weights: &[(String, f32)],
    clips: &BTreeMap<String, AnimationClip>,
    root_node_path: &str,
    playback_times: &mut BTreeMap<String, f32>,
    dt: f32,
) -> RootMotionDelta {
    let mut sum_trans = Vec3::ZERO;
    let mut sum_rot = Quat::IDENTITY;
    let mut acc_weight = 0.0f32;

    for (clip_name, w) in weights {
        if *w <= 1e-5 {
            continue;
        }
        let Some(clip) = clips.get(clip_name) else {
            continue;
        };
        let prev_t = playback_times.get(clip_name).copied().unwrap_or(0.0);
        let curr_t = prev_t + dt;
        let delta = extract_clip_root_motion_delta(clip, root_node_path, prev_t, curr_t);
        let next_wrapped = match clip.loop_mode {
            LoopMode::None => curr_t.clamp(0.0, clip.duration),
            LoopMode::Linear => curr_t.rem_euclid(clip.duration.max(1e-4)),
            LoopMode::PingPong => curr_t.rem_euclid((clip.duration * 2.0).max(1e-4)),
        };
        playback_times.insert(clip_name.clone(), next_wrapped);

        sum_trans += delta.translation * *w;
        if acc_weight <= 1e-6 {
            sum_rot = Quat::IDENTITY.slerp(delta.rotation, *w);
        } else {
            let ratio = *w / (acc_weight + *w);
            sum_rot = sum_rot.slerp(delta.rotation, ratio);
        }
        acc_weight += *w;
    }

    RootMotionDelta {
        translation: sum_trans,
        rotation: sum_rot.normalize(),
        scale: Vec3::ONE,
    }
}

/// Extracts exact root-motion `(translation, rotation, scale)` delta between `prev_time` and
/// `curr_time` on `clip`, handling linear loop wrap-around cleanly without backward teleport.
///
/// Mirrors `AnimationTree::get_root_motion_position` / `get_root_motion_rotation`
/// (`scene/animation/animation_mixer.cpp`).
pub fn extract_clip_root_motion_delta(
    clip: &AnimationClip,
    root_node_path: &str,
    prev_time: f32,
    curr_time: f32,
) -> RootMotionDelta {
    let dur = clip.duration.max(1e-4);
    let mut pos_track: Option<&[Keyframe<[f32; 3]>]> = None;
    let mut rot_track: Option<&[Keyframe<[f32; 4]>]> = None;

    for track in &clip.tracks {
        if track.node_path() != root_node_path {
            continue;
        }
        match track {
            AnimationTrack::Position3DTrack { keyframes, .. } if pos_track.is_none() => {
                pos_track = Some(keyframes);
            }
            AnimationTrack::RotationQuatTrack { keyframes, .. } if rot_track.is_none() => {
                rot_track = Some(keyframes);
            }
            _ => {}
        }
    }

    let sample_pos = |t: f32| -> Vec3 {
        pos_track
            .and_then(|kfs| sample_vec3_keyframes(kfs, t))
            .map_or(Vec3::ZERO, Vec3::from)
    };
    let sample_rot = |t: f32| -> Quat {
        rot_track
            .and_then(|kfs| sample_quat_keyframes(kfs, t))
            .map_or(Quat::IDENTITY, Quat::from_array)
            .normalize()
    };

    match clip.loop_mode {
        LoopMode::None => {
            let t0 = prev_time.clamp(0.0, dur);
            let t1 = curr_time.clamp(0.0, dur);
            let p0 = sample_pos(t0);
            let p1 = sample_pos(t1);
            let r0 = sample_rot(t0);
            let r1 = sample_rot(t1);
            RootMotionDelta {
                translation: r0.inverse() * (p1 - p0),
                rotation: (r1 * r0.inverse()).normalize(),
                scale: Vec3::ONE,
            }
        }
        LoopMode::Linear => {
            let loops_0 = (prev_time / dur).floor() as i32;
            let loops_1 = (curr_time / dur).floor() as i32;
            let t0 = prev_time.rem_euclid(dur);
            let t1 = curr_time.rem_euclid(dur);
            let full_loops = (loops_1 - loops_0).max(0) as usize;

            let p_start = sample_pos(0.0);
            let p_end = sample_pos(dur);
            let p0 = sample_pos(t0);
            let p1 = sample_pos(t1);

            let r_start = sample_rot(0.0);
            let r_end = sample_rot(dur);
            let r0 = sample_rot(t0);
            let r1 = sample_rot(t1);

            let (world_dp, dq) = if full_loops == 0 {
                (p1 - p0, (r1 * r0.inverse()).normalize())
            } else {
                let tail_p = p_end - p0;
                let loop_p = (p_end - p_start) * ((full_loops - 1) as f32);
                let head_p = p1 - p_start;
                let tail_r = r_end * r0.inverse();
                let head_r = r1 * r_start.inverse();
                (tail_p + loop_p + head_p, (head_r * tail_r).normalize())
            };

            RootMotionDelta {
                translation: r0.inverse() * world_dp,
                rotation: dq,
                scale: Vec3::ONE,
            }
        }
        LoopMode::PingPong => {
            let map_pp = |t: f32| -> f32 {
                let cyc = t.rem_euclid(dur * 2.0);
                if cyc <= dur { cyc } else { dur * 2.0 - cyc }
            };
            let t0 = map_pp(prev_time);
            let t1 = map_pp(curr_time);
            let p0 = sample_pos(t0);
            let p1 = sample_pos(t1);
            let r0 = sample_rot(t0);
            let r1 = sample_rot(t1);
            RootMotionDelta {
                translation: r0.inverse() * (p1 - p0),
                rotation: (r1 * r0.inverse()).normalize(),
                scale: Vec3::ONE,
            }
        }
    }
}

/// Applies local-space [`RootMotionDelta`] to a character's [`ForeplayTransform3D`].
pub fn apply_root_motion_to_transform(transform: &mut ForeplayTransform3D, delta: RootMotionDelta) {
    transform.translation += transform.rotation_quat * delta.translation;
    transform.rotation_quat = (transform.rotation_quat * delta.rotation).normalize();
    transform.scale *= delta.scale;
}

fn sample_keyframe_pair<T>(kfs: &[Keyframe<T>], t: f32) -> Option<(&T, &T, f32)> {
    if kfs.is_empty() {
        return None;
    }
    if kfs.len() == 1 || t <= kfs[0].time {
        return Some((&kfs[0].value, &kfs[0].value, 0.0));
    }
    if let Some(last) = kfs.last()
        && t >= last.time
    {
        return Some((&last.value, &last.value, 0.0));
    }
    let idx = kfs.partition_point(|k| k.time <= t);
    let k0 = &kfs[idx - 1];
    let k1 = &kfs[idx];
    let f = ((t - k0.time) / (k1.time - k0.time).max(1e-6)).clamp(0.0, 1.0);
    Some((&k0.value, &k1.value, f))
}

fn sample_vec3_keyframes(kfs: &[Keyframe<[f32; 3]>], t: f32) -> Option<[f32; 3]> {
    let (a, b, f) = sample_keyframe_pair(kfs, t)?;
    Some([
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
    ])
}

fn sample_quat_keyframes(kfs: &[Keyframe<[f32; 4]>], t: f32) -> Option<[f32; 4]> {
    let (a, b, f) = sample_keyframe_pair(kfs, t)?;
    let q0 = Quat::from_array(*a).normalize();
    let q1 = Quat::from_array(*b).normalize();
    Some(q0.slerp(q1, f).to_array())
}

// Re-export StateMachine convenience check so callers importing `skeleton_modifiers` can use all nodes.
pub type StateMachineNode = AnimationNodeStateMachine;
pub type BlendSpace1DNode = AnimationNodeBlendSpace1D;
pub type BlendSpace2DNode = AnimationNodeBlendSpace2D;
pub type Blend2Node = AnimationNodeBlend2;
pub type OneShotNode = AnimationNodeOneShot;
pub type AnimationNodeClip = AnimationNodeAnimation;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim_tree::Bone3D;

    fn make_chain_skeleton(links: usize, link_len: f32) -> Skeleton3D {
        let mut skel = Skeleton3D::new();
        for i in 0..links {
            let parent = if i == 0 { None } else { Some(i - 1) };
            let rest = if i == 0 {
                Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0))
            } else {
                Mat4::from_translation(Vec3::new(0.0, -link_len, 0.0))
            };
            skel.add_bone(Bone3D::new(format!("Bone{i}"), parent).with_rest(rest));
        }
        skel.evaluate_global_poses();
        skel
    }

    #[test]
    fn spring_bone_xpbd_stability_and_capsule_deflection() {
        let mut skel = make_chain_skeleton(5, 0.25);
        let mut sim = SpringBoneSimulator3D::new();
        let mut chain = SpringChainConfig::new(
            vec![0, 1, 2, 3, 4],
            SpringBoneJointConfig {
                stiffness: 0.35,
                drag: 0.15,
                gravity: 9.81,
                gravity_direction: Vec3::NEG_Y,
                radius: 0.06,
                cone_limit_rad: Some(1.2),
            },
        );
        chain.extend_end_bone = true;
        chain.end_bone_length = 0.25;
        sim.add_chain(chain);

        // Capsule blocking right below bone root (like a shoulder/torso)
        let cap_center = Vec3::new(0.15, 1.4, 0.0);
        sim.add_collider(SpringCollider3D::Capsule {
            bone_idx: None,
            start_offset: cap_center - Vec3::new(0.0, 0.25, 0.0),
            end_offset: cap_center + Vec3::new(0.0, 0.25, 0.0),
            radius: 0.22,
        });
        sim.external_force = Vec3::new(12.0, 0.0, 0.0);

        for _ in 0..180 {
            sim.apply(&mut skel, 1.0 / 60.0);
            let pts = sim.chain_positions(0).unwrap();
            for p in &pts {
                assert!(p.is_finite(), "spring bone particle must remain finite");
            }
            // Exact bone segment length preservation
            for w in pts.windows(2) {
                let d = w[0].distance(w[1]);
                assert!((d - 0.25).abs() < 1e-3, "segment length drifted: {d}");
            }
            // No penetration into capsule collider
            for p in pts.iter().skip(1) {
                let ab = Vec3::new(0.0, 0.5, 0.0);
                let a = cap_center - Vec3::new(0.0, 0.25, 0.0);
                let t = ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
                let closest = a + ab * t;
                let dist = p.distance(closest);
                assert!(
                    dist >= 0.22 + 0.06 - 1e-3,
                    "spring particle penetrated capsule (dist = {dist})"
                );
            }
        }
    }

    #[test]
    fn bone_attachment_look_at_and_physical_bone_blend() {
        let mut skel = Skeleton3D::new();
        skel.add_bone(
            Bone3D::new("Spine", None).with_rest(Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0))),
        );
        skel.add_bone(
            Bone3D::new("Head", Some(0))
                .with_rest(Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0))),
        );

        let mut look = LookAtModifier3D::new("Head");
        look.forward_axis = BoneAxis::PosZ;
        look.target_position = Vec3::new(2.0, 1.5, 2.0);
        look.cone_limit_angle = Some(0.6);
        look.apply(&mut skel, 0.016);

        let head_fwd = (skel.bones[1].global_pose.transform_vector3(Vec3::Z)).normalize();
        // Should rotate toward +X/+Z without exceeding 0.6 rad cone limit from +Z
        let angle_from_z = head_fwd.dot(Vec3::Z).clamp(-1.0, 1.0).acos();
        assert!(head_fwd.x > 0.2);
        assert!(angle_from_z <= 0.61);

        let mut attach =
            BoneAttachment3D::new("Head").with_offset(Mat4::from_translation(Vec3::Y * 0.2));
        let world_xform = attach
            .compute_world_transform(&mut skel, Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)))
            .expect("attachment transform");
        assert!((world_xform.w_axis.truncate() - Vec3::new(10.0, 1.7, 0.0)).length() < 0.2);

        // Ragdoll blend 50% between animated head and dropped physics body
        let mut ragdoll = PhysicalBoneSimulator3D::new();
        ragdoll.add_physical_bone(PhysicalBoneEntry::new(1, "Head"));
        ragdoll.start_simulation(&mut skel);
        ragdoll.set_simulated_body_global(1, Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0)));
        ragdoll.influence = 0.5;
        ragdoll.apply(&mut skel, 0.016);
        assert!((skel.bones[1].global_pose.w_axis.y - 1.0).abs() < 1e-4);
    }

    #[test]
    fn root_motion_extraction_with_looping_and_timescale() {
        let mut clip = AnimationClip::new("Walk", 1.0).with_loop(LoopMode::Linear);
        clip.add_track(AnimationTrack::Position3DTrack {
            node_path: "Root".into(),
            keyframes: vec![
                Keyframe::new(0.0, [0.0, 0.0, 0.0]),
                Keyframe::new(1.0, [0.0, 0.0, 4.0]),
            ],
            interpolation: crate::animation::InterpolationMode::Linear,
        });

        let mut clips = BTreeMap::new();
        clips.insert("Walk".into(), clip);

        // Crossing loop boundary 0.8s -> 1.2s must yield +1.6m Z forward, NOT negative jump!
        let d_wrap = extract_clip_root_motion_delta(&clips["Walk"], "Root", 0.8, 1.2);
        assert!((d_wrap.translation.z - 1.6).abs() < 1e-4);

        let mut node = AnimGraphNode::TimeScale(AnimationNodeTimeScale::new(
            AnimGraphNode::Base(AnimationTreeNode::Animation(AnimationNodeAnimation::new(
                "Walk",
            ))),
            2.0,
        ));
        let mut times = BTreeMap::new();
        let params = BTreeMap::new();
        let delta =
            node.evaluate_root_motion(&clips, "Root", 0.25, 0.0, [0.0, 0.0], &mut times, &params);
        assert!((delta.translation.z - 2.0).abs() < 1e-4);
    }

    #[test]
    fn root_motion_across_blendspace_statemachine_add2_sub2_transition() {
        let mut idle = AnimationClip::new("Idle", 1.0).with_loop(LoopMode::Linear);
        idle.add_track(AnimationTrack::Position3DTrack {
            node_path: "Root".into(),
            keyframes: vec![
                Keyframe::new(0.0, [0.0, 0.0, 0.0]),
                Keyframe::new(1.0, [0.0, 0.0, 0.0]),
            ],
            interpolation: crate::animation::InterpolationMode::Linear,
        });
        let mut walk = AnimationClip::new("Walk", 1.0).with_loop(LoopMode::Linear);
        walk.add_track(AnimationTrack::Position3DTrack {
            node_path: "Root".into(),
            keyframes: vec![
                Keyframe::new(0.0, [0.0, 0.0, 0.0]),
                Keyframe::new(1.0, [0.0, 0.0, 4.0]),
            ],
            interpolation: crate::animation::InterpolationMode::Linear,
        });
        let mut dash = AnimationClip::new("Dash", 1.0).with_loop(LoopMode::Linear);
        dash.add_track(AnimationTrack::Position3DTrack {
            node_path: "Root".into(),
            keyframes: vec![
                Keyframe::new(0.0, [0.0, 0.0, 0.0]),
                Keyframe::new(1.0, [0.0, 0.0, 8.0]),
            ],
            interpolation: crate::animation::InterpolationMode::Linear,
        });

        let mut clips = BTreeMap::new();
        clips.insert("Idle".into(), idle);
        clips.insert("Walk".into(), walk);
        clips.insert("Dash".into(), dash);

        // BlendSpace1D midpoint between Walk (4m/s) and Dash (8m/s) at param=0.5 -> 6m/s
        let mut bs1 = AnimationNodeBlendSpace1D::new();
        bs1.add_point(0.0, "Walk");
        bs1.add_point(1.0, "Dash");
        let mut bs_node = AnimGraphNode::Base(AnimationTreeNode::BlendSpace1D(bs1));
        let mut times = BTreeMap::new();
        let params = BTreeMap::new();
        let d_bs =
            bs_node.evaluate_root_motion(&clips, "Root", 0.5, 0.5, [0.0, 0.0], &mut times, &params);
        assert!((d_bs.translation.z - 3.0).abs() < 1e-4);

        // Add2 + Sub2 + Transition + StateMachine
        let mut sm = AnimationNodeStateMachine::new();
        sm.add_state("Idle", "Idle");
        sm.add_state("Walk", "Walk");
        sm.add_transition(crate::animation::StateTransition::new("Idle", "Walk", 0.2));
        sm.travel("Walk").unwrap();

        let mut trans = AnimationNodeTransition::new(0.2);
        trans.add_input(
            "Locomotion",
            AnimGraphNode::Base(AnimationTreeNode::StateMachine(sm)),
        );
        trans.add_input(
            "Dash",
            AnimGraphNode::Base(AnimationTreeNode::Animation(AnimationNodeAnimation::new(
                "Dash",
            ))),
        );
        assert!(trans.transition_to("Dash"));

        let mut graph = AnimGraphNode::Add2(AnimationNodeAdd2::new(
            AnimGraphNode::Transition(trans),
            AnimGraphNode::Sub2(AnimationNodeSub2::new(
                AnimGraphNode::Base(AnimationTreeNode::Animation(AnimationNodeAnimation::new(
                    "Dash",
                ))),
                AnimGraphNode::Base(AnimationTreeNode::Animation(AnimationNodeAnimation::new(
                    "Walk",
                ))),
                0.5,
            )),
            0.5,
        ));
        let mut times2 = BTreeMap::new();
        let d_graph =
            graph.evaluate_root_motion(&clips, "Root", 0.1, 0.0, [0.0, 0.0], &mut times2, &params);
        assert!(d_graph.translation.z > 0.2);
        assert!(d_graph.translation.is_finite());

        // SkeletonModifierStack executes multiple modifiers in order
        let mut skel = make_chain_skeleton(3, 0.3);
        let mut stack = SkeletonModifierStack::new();
        stack.push(LookAtModifier3D::new("Bone1"));
        stack.push(SpringBoneSimulator3D::new());
        stack.evaluate(&mut skel, 1.0 / 60.0);
        assert_eq!(stack.len(), 2);
    }
}
