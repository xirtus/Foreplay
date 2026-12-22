//! UE 5.9 ControlRig PBIK, Spline-IK, Secondary Spring Dynamics & DeformerGraph Kernels
//! (`foreplay-core::controlrig_deformer`, `MPL-2.0`).
//!
//! Clean-room implementations modeled on Unreal Engine 5.9 C++ subsystems (`#025–#036`):
//! - [`FullBodyPbikSolver`], [`PbikJointSetting`], [`PbikEffector`], [`PbikJointLimit`]:
//!   Scale-invariant XPBD full-body multi-effector inverse kinematics with Swing-Twist hinge
//!   and cone limits, stiffness-weighted bending, preferred-angle singularity avoidance,
//!   exact bone-length preservation, and local rotation extraction (mirrors UE 5.9 `FPBIKSolver`).
//! - [`CatmullRomControlSpline`], [`SplineIkChainSolver`]:
//!   Centripetal Catmull-Rom 3D curves with monotonic arc-length lookup tables (`sample_at_distance`),
//!   Double-Reflection Rotation Minimizing Frames (zero Frenet gimbal flips), exact chord-length
//!   bone chain fitting (or squash-and-stretch scaling), and smooth twist roll distribution
//!   (mirrors UE 5.9 `FControlRigSpline` & `FRigUnit_FitChainToSplineCurve`).
//! - [`ControlRigSpringChain`]:
//!   Closed-form analytical damped harmonic spring solver in world space with angular cone
//!   clamping and exact bone-length preservation for ponytails, antennae, holsters, and scabbards
//!   (mirrors UE 5.9 `ControlRigDynamics` / `FRigUnit_SpringInterpV2`).
//! - [`DualQuatSkin`], [`evaluate_dqs_vertex_batch`], [`PackedMorphDeltaTarget`],
//!   [`FfdLatticeCage3D`], and [`DEFORMER_DQS_WGSL`]:
//!   Volume-preserving Dual-Quaternion Skinning (`q_r + epsilon * q_d`) with antipodal
//!   hemisphere alignment, sparse quantized `i16` morph delta decompression, trilinear/Bernstein
//!   3D FFD lattice deformation, and a ready-to-compile WGSL compute kernel
//!   (mirrors UE 5.9 `DeformerGraph` / `OptimusCore` & `MorphTargets.usf`).

use crate::anim_tree::Skeleton3D;
use bevy_math::{Mat3, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

// ============================================================================
// 1. ControlRig Full-Body Position-Based IK (PBIK) — Mirrors UE 5.9 `FPBIKSolver`
// ============================================================================

/// Rotational joint constraint applied between a bone and its parent in [`FullBodyPbikSolver`].
///
/// Mirrors UE 5.9 `PBIK::ELimitType` (`PBIKBody.h`) and `FJointConstraint` (`PBIKConstraint.h`),
/// upgraded from Euler axis projections to singularity-free Swing-Twist quaternion clamping.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Default)]
pub enum PbikJointLimit {
    /// Unconstrained 3-DOF ball-and-socket rotation.
    #[default]
    Free,
    /// Rigidly locked relative to the reference local rotation.
    Locked,
    /// 1-DOF revolute hinge around `axis` (in the child's reference local space) clamped to `[min_rad, max_rad]`.
    Hinge {
        axis: Vec3,
        min_rad: f32,
        max_rad: f32,
    },
    /// Ball-and-socket cone limit restricting angular swing and axial twist around the bone's aim axis.
    Cone {
        swing_limit_rad: f32,
        twist_limit_rad: f32,
    },
}

/// Per-bone stiffness, joint limits, and preferred-angle hints for [`FullBodyPbikSolver`].
///
/// Mirrors UE 5.9 `FPBIKBoneSetting` (`PBIK_Shared.h`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PbikJointSetting {
    /// Resistance to rotation in `[0.0, 1.0]` (`0.0` = fully flexible, `1.0` = rigid).
    pub rotation_stiffness: f32,
    /// Resistance to translation in `[0.0, 1.0]` (`0.0` = free, `1.0` = position-locked).
    pub position_stiffness: f32,
    /// Joint rotation limit relative to the input/reference local orientation.
    pub limit: PbikJointLimit,
    /// Local Euler XYZ angles (radians) biasing compressed chains (knees/elbows) away from singularities.
    pub preferred_angles: Vec3,
    /// Enables `preferred_angles` pre-bending when the effector chain is compressed.
    pub use_preferred_angles: bool,
    /// Optional local twist/aim axis for `PbikJointLimit::Cone` (`None` infers from child bone direction).
    pub twist_axis: Option<Vec3>,
}

impl Default for PbikJointSetting {
    fn default() -> Self {
        Self {
            rotation_stiffness: 0.0,
            position_stiffness: 0.0,
            limit: PbikJointLimit::Free,
            preferred_angles: Vec3::ZERO,
            use_preferred_angles: false,
            twist_axis: None,
        }
    }
}

/// Multi-effector goal driving a bone in [`FullBodyPbikSolver`].
///
/// Mirrors UE 5.9 `FPBIKEffector` & `PBIK::FEffectorSettings` (`PBIKSolver.h`, `RigUnit_PBIK.h`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PbikEffector {
    /// Target bone index in the solver skeleton.
    pub bone_index: usize,
    /// Desired world-space position.
    pub target_position: Vec3,
    /// Desired world-space rotation.
    pub target_rotation: Quat,
    /// Blend `[0.0, 1.0]` between input bone position and `target_position`.
    pub position_alpha: f32,
    /// Blend `[0.0, 1.0]` between input bone rotation and `target_rotation`.
    pub rotation_alpha: f32,
    /// Pulling weight `[0.0, 1.0]`; `0.0` acts as a soft stabilizer without active pull.
    pub strength_alpha: f32,
    /// Whole-chain pre-rotation blend `[0.0, 1.0]` before XPBD iterations.
    pub pull_chain_alpha: f32,
    /// Effector bone orientation lock `[0.0, 1.0]`.
    pub pin_rotation: f32,
    /// Explicit sub-chain depth (`0` walks up to nearest branch fork or solver root).
    pub chain_depth: usize,
}

impl PbikEffector {
    /// Creates a position-only effector targeting `target_position` with full pull strength.
    pub fn at_position(bone_index: usize, target_position: Vec3) -> Self {
        Self {
            bone_index,
            target_position,
            target_rotation: Quat::IDENTITY,
            position_alpha: 1.0,
            rotation_alpha: 0.0,
            strength_alpha: 1.0,
            pull_chain_alpha: 1.0,
            pin_rotation: 0.0,
            chain_depth: 0,
        }
    }

    /// Creates a full 6-DOF transform effector targeting both `target_position` and `target_rotation`.
    pub fn with_transform(bone_index: usize, target_position: Vec3, target_rotation: Quat) -> Self {
        Self {
            bone_index,
            target_position,
            target_rotation: target_rotation.normalize(),
            position_alpha: 1.0,
            rotation_alpha: 1.0,
            strength_alpha: 1.0,
            pull_chain_alpha: 1.0,
            pin_rotation: 1.0,
            chain_depth: 0,
        }
    }
}

/// Root-motion behavior during a full-body PBIK solve.
///
/// Mirrors UE 5.9 `EPBIKRootBehavior` (`PBIKSolver.h`), plus [`Self::PinRootPositionOnly`] for
/// wall-mounted single-chain articulated arms whose base joint may pivot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PbikRootBehavior {
    /// Pre-translates and softly pre-rotates the entire rig toward deformed effector centroids before solving.
    #[default]
    PrePull,
    /// Locks solver root translation and rotation strictly to its input pose.
    PinToInput,
    /// Locks solver root translation to its input pose while permitting root rotation.
    PinRootPositionOnly,
    /// Leaves the solver root completely free to move under joint/effector constraints.
    Free,
}

/// Global solver parameters for [`FullBodyPbikSolver`].
///
/// Mirrors UE 5.9 `FPBIKSolverSettings` (`PBIKSolver.h`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PbikSolverSettings {
    /// Number of main XPBD constraint passes.
    pub iterations: usize,
    /// Optional sub-chain pre-solve passes with non-chain bones locked.
    pub sub_iterations: usize,
    /// Global bone mass scale multiplier.
    pub mass_multiplier: f32,
    /// When `false` (default), enforces exact input bone segment lengths.
    pub allow_stretch: bool,
    /// Behavior of the solver root bone.
    pub root_behavior: PbikRootBehavior,
    /// Pre-pull translation blend `[0.0, 1.0]` when `root_behavior == PrePull`.
    pub pre_pull_position_alpha: f32,
    /// Pre-pull rotation blend `[0.0, 1.0]` when `root_behavior == PrePull`.
    pub pre_pull_rotation_alpha: f32,
    /// Global multiplier for effector `pull_chain_alpha` in `[0.0, 1.0]`.
    pub global_pull_chain_alpha: f32,
    /// Maximum per-iteration rotation step (radians) for stability.
    pub max_angle_per_iter_rad: f32,
    /// Successive over-relaxation factor in `[1.0, 2.0]`.
    pub over_relaxation: f32,
}

impl Default for PbikSolverSettings {
    fn default() -> Self {
        Self {
            iterations: 32,
            sub_iterations: 4,
            mass_multiplier: 1.0,
            allow_stretch: false,
            root_behavior: PbikRootBehavior::PrePull,
            pre_pull_position_alpha: 1.0,
            pre_pull_rotation_alpha: 0.15,
            global_pull_chain_alpha: 1.0,
            max_angle_per_iter_rad: 35.0_f32.to_radians(),
            over_relaxation: 1.3,
        }
    }
}

/// Input bone definition for [`FullBodyPbikSolver`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PbikBoneInput {
    pub name: String,
    pub parent: Option<usize>,
    pub world_position: Vec3,
    pub world_rotation: Quat,
}

/// Solved bone transform output from [`FullBodyPbikSolver`], including extracted local pose.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PbikBoneOutput {
    pub world_position: Vec3,
    pub world_rotation: Quat,
    pub local_position: Vec3,
    pub local_rotation: Quat,
}

/// Internal rigid body attached to an active solved bone with children (or solver root).
#[derive(Clone, Debug)]
struct PbikBodyState {
    bone_idx: usize,
    pos: Vec3,
    rot: Quat,
    bone_local_offset: Vec3,
    char_len: f32,
    inv_mass: f32,
    setting: PbikJointSetting,
    twist_axis: Vec3,
    ref_local_rot: Quat,
    parent_body_idx: Option<usize>,
    pin_local_to_parent: Vec3,
    pin_local_to_self: Vec3,
    locked_by_sub_solve: bool,
    part_of_sub_chain: bool,
}

/// Internal effector state bound to its driving rigid body.
#[derive(Clone, Debug)]
struct PbikEffectorRuntime {
    effector: PbikEffector,
    body_idx: usize,
    pin_local: Vec3,
    orig_pos: Vec3,
    goal_pos: Vec3,
    goal_rot: Quat,
    chain_body_indices: Vec<usize>,
    chain_root_body_idx: Option<usize>,
    dist_to_chain_root_input: f32,
    dist_to_chain_root_along_bones: f32,
}

/// Clean-room Position-Based Full-Body Inverse Kinematics solver.
///
/// Mirrors UE 5.9 `FPBIKSolver` (`Experimental/FullBodyIK/Source/PBIK/Public/Core/PBIKSolver.h`),
/// solving all active effectors simultaneously using scale-invariant XPBD constraints and
/// singularity-free Swing-Twist quaternion limits.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FullBodyPbikSolver {
    bones: Vec<PbikBoneInput>,
    settings: Vec<PbikJointSetting>,
    solver_root: usize,
}

impl FullBodyPbikSolver {
    /// Creates an empty [`FullBodyPbikSolver`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a [`FullBodyPbikSolver`] from an existing [`Skeleton3D`] global pose.
    pub fn from_skeleton_3d(skeleton: &mut Skeleton3D) -> Self {
        skeleton.evaluate_global_poses();
        let mut solver = Self::new();
        for bone in &skeleton.bones {
            let (_, rot, pos) = bone.global_pose.to_scale_rotation_translation();
            solver.add_bone(&bone.name, bone.parent_idx, pos, rot);
        }
        solver
    }

    /// Appends a bone to the solver skeleton and returns its bone index.
    pub fn add_bone(
        &mut self,
        name: impl Into<String>,
        parent: Option<usize>,
        world_position: Vec3,
        world_rotation: Quat,
    ) -> usize {
        let idx = self.bones.len();
        self.bones.push(PbikBoneInput {
            name: name.into(),
            parent,
            world_position,
            world_rotation: world_rotation.normalize(),
        });
        self.settings.push(PbikJointSetting::default());
        if idx == 0 || parent.is_none() && self.solver_root == 0 {
            self.solver_root = 0;
        }
        idx
    }

    /// Sets the solver root bone index (bones above this bone are left untouched).
    pub fn set_solver_root(&mut self, root_index: usize) {
        if root_index < self.bones.len() {
            self.solver_root = root_index;
        }
    }

    /// Updates a bone's input world transform in-place before calling [`Self::solve`].
    pub fn set_bone_input_pose(
        &mut self,
        bone_index: usize,
        world_position: Vec3,
        world_rotation: Quat,
    ) {
        if let Some(bone) = self.bones.get_mut(bone_index) {
            bone.world_position = world_position;
            bone.world_rotation = world_rotation.normalize();
        }
    }

    /// Configures stiffness, joint limits, and preferred angles for `bone_index`.
    pub fn set_joint_setting(&mut self, bone_index: usize, setting: PbikJointSetting) {
        if let Some(slot) = self.settings.get_mut(bone_index) {
            *slot = setting;
        }
    }

    /// Looks up a bone index by name.
    pub fn find_bone(&self, name: &str) -> Option<usize> {
        self.bones.iter().position(|b| b.name == name)
    }

    /// Returns the number of bones registered in the solver.
    pub fn bone_count(&self) -> usize {
        self.bones.len()
    }

    /// Returns the rest segment length between `bone_index` and its parent (`0.0` for root).
    pub fn segment_length(&self, bone_index: usize) -> f32 {
        let Some(bone) = self.bones.get(bone_index) else {
            return 0.0;
        };
        let Some(parent_idx) = bone
            .parent
            .and_then(|p| (p < self.bones.len()).then_some(p))
        else {
            return 0.0;
        };
        bone.world_position
            .distance(self.bones[parent_idx].world_position)
    }

    /// Solves full-body IK for all provided `effectors` simultaneously and returns per-bone outputs.
    pub fn solve(
        &self,
        effectors: &[PbikEffector],
        solver_settings: &PbikSolverSettings,
    ) -> Vec<PbikBoneOutput> {
        let n = self.bones.len();
        if n == 0 {
            return Vec::new();
        }

        let root_idx = self.solver_root.min(n - 1);
        let children = self.build_children_list();
        let topo_order = self.topological_order(&children);

        // Compute rest local positions/rotations and segment lengths relative to parent.
        let mut rest_local_pos = vec![Vec3::ZERO; n];
        let mut rest_local_rot = vec![Quat::IDENTITY; n];
        let mut bone_lengths = vec![0.0_f32; n];

        for &idx in &topo_order {
            let bone = &self.bones[idx];
            if let Some(p) = bone.parent.filter(|&p| p < n) {
                let p_rot_inv = self.bones[p].world_rotation.inverse();
                rest_local_pos[idx] =
                    p_rot_inv * (bone.world_position - self.bones[p].world_position);
                rest_local_rot[idx] = (p_rot_inv * bone.world_rotation).normalize();
                bone_lengths[idx] = rest_local_pos[idx].length();
            } else {
                rest_local_pos[idx] = bone.world_position;
                rest_local_rot[idx] = bone.world_rotation;
            }
        }

        // Fast path: if no active effectors, preserve input transforms cleanly.
        if effectors.is_empty() {
            return (0..n)
                .map(|i| PbikBoneOutput {
                    world_position: self.bones[i].world_position,
                    world_rotation: self.bones[i].world_rotation,
                    local_position: rest_local_pos[i],
                    local_rotation: rest_local_rot[i],
                })
                .collect();
        }

        // Determine solved branch and active bones walked up from each effector to solver root.
        let mut in_solved_branch = vec![false; n];
        in_solved_branch[root_idx] = true;
        for &idx in &topo_order {
            if let Some(p) = self.bones[idx].parent.filter(|&p| p < n)
                && in_solved_branch[p]
            {
                in_solved_branch[idx] = true;
            }
        }

        let mut is_solved = vec![false; n];
        let mut valid_effectors = Vec::new();
        for eff in effectors {
            if eff.bone_index < n && in_solved_branch[eff.bone_index] {
                valid_effectors.push(*eff);
                let mut cur = Some(eff.bone_index);
                while let Some(b) = cur {
                    is_solved[b] = true;
                    if b == root_idx {
                        break;
                    }
                    cur = self.bones[b].parent.filter(|&p| p < n);
                }
            }
        }

        if valid_effectors.is_empty() {
            return (0..n)
                .map(|i| PbikBoneOutput {
                    world_position: self.bones[i].world_position,
                    world_rotation: self.bones[i].world_rotation,
                    local_position: rest_local_pos[i],
                    local_rotation: rest_local_rot[i],
                })
                .collect();
        }

        // Mark sub-roots (branch points, solver root, or bones holding effectors).
        let mut is_effector_bone = vec![false; n];
        for eff in &valid_effectors {
            is_effector_bone[eff.bone_index] = true;
        }
        let mut solved_children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &idx in &topo_order {
            if is_solved[idx]
                && idx != root_idx
                && let Some(p) = self.bones[idx].parent.filter(|&p| p < n)
            {
                solved_children[p].push(idx);
            }
        }
        let mut is_sub_root = vec![false; n];
        for idx in 0..n {
            is_sub_root[idx] =
                solved_children[idx].len() > 1 || idx == root_idx || is_effector_bone[idx];
        }

        // Create rigid bodies for solved bones that have solved children (or solver root).
        let mut bone_to_body: Vec<Option<usize>> = vec![None; n];
        let mut bodies: Vec<PbikBodyState> = Vec::new();

        // Build bodies in root-to-leaf order using `topo_order`.
        for &idx in &topo_order {
            if !is_solved[idx] {
                continue;
            }
            if idx != root_idx && solved_children[idx].is_empty() {
                continue;
            }

            let bone = &self.bones[idx];
            let mut centroid = bone.world_position;
            let mut mass = 0.0_f32;
            for &c in &solved_children[idx] {
                centroid += self.bones[c].world_position;
                mass += bone.world_position.distance(self.bones[c].world_position);
            }
            let count = (solved_children[idx].len() + 1) as f32;
            centroid /= count;

            let avg_child_len = if solved_children[idx].is_empty() {
                0.25
            } else {
                (mass / solved_children[idx].len() as f32).max(0.05)
            };
            let eff_mass = (mass.max(0.1) * solver_settings.mass_multiplier.max(0.05)).max(0.05);
            let inv_mass = 1.0 / eff_mass;

            let twist_axis = self.infer_twist_axis(idx, &solved_children[idx], &rest_local_pos);
            let setting = self.settings[idx];
            let parent_body_idx = if idx == root_idx {
                None
            } else {
                bone.parent
                    .and_then(|p| bone_to_body.get(p).copied().flatten())
            };

            let body_idx = bodies.len();
            bone_to_body[idx] = Some(body_idx);
            bodies.push(PbikBodyState {
                bone_idx: idx,
                pos: centroid,
                rot: bone.world_rotation,
                bone_local_offset: bone.world_rotation.inverse() * (bone.world_position - centroid),
                char_len: avg_child_len,
                inv_mass,
                setting,
                twist_axis,
                ref_local_rot: rest_local_rot[idx],
                parent_body_idx,
                pin_local_to_parent: Vec3::ZERO,
                pin_local_to_self: Vec3::ZERO,
                locked_by_sub_solve: false,
                part_of_sub_chain: false,
            });
        }

        // Initialize joint socket offsets in parent & self local frames.
        for b_idx in 0..bodies.len() {
            if let Some(p_body_idx) = bodies[b_idx].parent_body_idx {
                let joint_world = self.bones[bodies[b_idx].bone_idx].world_position;
                let p_pos = bodies[p_body_idx].pos;
                let p_rot_inv = bodies[p_body_idx].rot.inverse();
                let s_pos = bodies[b_idx].pos;
                let s_rot_inv = bodies[b_idx].rot.inverse();
                bodies[b_idx].pin_local_to_parent = p_rot_inv * (joint_world - p_pos);
                bodies[b_idx].pin_local_to_self = s_rot_inv * (joint_world - s_pos);
            }
        }

        let root_body_idx = bone_to_body[root_idx].unwrap_or(0);
        let mut root_pos_locked = false;
        let mut root_rot_locked = false;
        match solver_settings.root_behavior {
            PbikRootBehavior::PinToInput => {
                bodies[root_body_idx].inv_mass = 0.0;
                root_pos_locked = true;
                root_rot_locked = true;
            }
            PbikRootBehavior::PinRootPositionOnly => {
                root_pos_locked = true;
            }
            PbikRootBehavior::PrePull | PbikRootBehavior::Free => {}
        }

        // Build effector runtimes & determine sub-chains.
        let mut eff_runtimes: Vec<PbikEffectorRuntime> = Vec::with_capacity(valid_effectors.len());
        let mut has_sub_chains = false;

        for eff in &valid_effectors {
            let eff_bone = &self.bones[eff.bone_index];
            let host_bone_idx = if eff.bone_index == root_idx {
                root_idx
            } else if let Some(b_idx) = bone_to_body[eff.bone_index] {
                bodies[b_idx].bone_idx
            } else {
                eff_bone.parent.unwrap_or(root_idx)
            };
            let body_idx = bone_to_body[host_bone_idx].unwrap_or(root_body_idx);

            let orig_pos = eff_bone.world_position;
            let orig_rot = eff_bone.world_rotation;
            let mut goal_pos =
                orig_pos.lerp(eff.target_position, eff.position_alpha.clamp(0.0, 1.0));
            let goal_rot = orig_rot.slerp(
                eff.target_rotation.normalize(),
                eff.rotation_alpha.clamp(0.0, 1.0),
            );

            if root_pos_locked && !solver_settings.allow_stretch {
                let max_chain_len =
                    chain_length_to_root(&self.bones, &bone_lengths, eff.bone_index, root_idx);
                let delta = goal_pos - self.bones[root_idx].world_position;
                if delta.length() > max_chain_len && max_chain_len > 1e-5 {
                    goal_pos =
                        self.bones[root_idx].world_position + delta.normalize() * max_chain_len;
                }
            }

            // Walk upward to build sub-chain body list.
            let mut chain_bodies = Vec::new();
            let mut chain_root_body_idx = None;
            let mut dist_along = 0.0_f32;
            let mut cur_bone = eff.bone_index;
            let mut depth = 1_usize;
            if let Some(bi) = bone_to_body[cur_bone] {
                chain_bodies.push(bi);
            }
            while cur_bone != root_idx {
                let Some(parent_bone) = self.bones[cur_bone].parent.filter(|&p| p < n) else {
                    break;
                };
                dist_along += bone_lengths[cur_bone];
                if let Some(p_bi) = bone_to_body[parent_bone] {
                    if !chain_bodies.contains(&p_bi) {
                        chain_bodies.push(p_bi);
                    }
                    bodies[p_bi].part_of_sub_chain = true;
                }
                let at_any_root = is_sub_root[parent_bone] || parent_bone == root_idx;
                let at_chain_root = if eff.chain_depth > 0 {
                    depth >= eff.chain_depth || parent_bone == root_idx
                } else {
                    at_any_root
                };
                if at_chain_root {
                    chain_root_body_idx = bone_to_body[parent_bone];
                    break;
                }
                depth += 1;
                cur_bone = parent_bone;
            }
            if eff.chain_depth > 0 {
                has_sub_chains = true;
            }

            let dist_to_chain_root_input = chain_root_body_idx
                .map(|r_bi| {
                    self.bones[bodies[r_bi].bone_idx]
                        .world_position
                        .distance(orig_pos)
                })
                .unwrap_or(0.0);

            let pin_local = bodies[body_idx].rot.inverse() * (orig_pos - bodies[body_idx].pos);
            eff_runtimes.push(PbikEffectorRuntime {
                effector: *eff,
                body_idx,
                pin_local,
                orig_pos,
                goal_pos,
                goal_rot,
                chain_body_indices: chain_bodies,
                chain_root_body_idx,
                dist_to_chain_root_input,
                dist_to_chain_root_along_bones: dist_along,
            });
        }

        // Step 1: Root PrePull (shape-matching translation & rotation across effectors).
        if solver_settings.root_behavior == PbikRootBehavior::PrePull {
            apply_root_pre_pull(
                &mut bodies,
                root_body_idx,
                &eff_runtimes,
                solver_settings.pre_pull_position_alpha,
                solver_settings.pre_pull_rotation_alpha,
            );
        }

        // Step 2: Preferred angles to bias knees/elbows away from straight-line singularities.
        apply_preferred_angles(&mut bodies, &eff_runtimes, &self.bones);
        if !solver_settings.allow_stretch {
            remove_stretch_root_to_leaf(&mut bodies, 1.0);
        }

        // Step 3: Pull chain pre-alignment for dense/long limbs.
        if solver_settings.global_pull_chain_alpha > 1e-5 {
            apply_pull_chain_alpha(
                &mut bodies,
                &eff_runtimes,
                solver_settings.global_pull_chain_alpha,
                root_pos_locked,
            );
        }

        // Step 4: Optional sub-chain pre-solve iterations.
        if has_sub_chains && solver_settings.sub_iterations > 0 {
            for b in &mut bodies {
                b.locked_by_sub_solve = !b.part_of_sub_chain;
            }
            for iter in 0..solver_settings.sub_iterations {
                run_pbik_iteration(
                    &mut bodies,
                    &eff_runtimes,
                    solver_settings,
                    iter,
                    solver_settings.sub_iterations,
                    root_body_idx,
                    root_pos_locked,
                    root_rot_locked,
                );
            }
            for b in &mut bodies {
                b.locked_by_sub_solve = false;
            }
        }

        // Step 5: Main XPBD solve iterations (all effectors solved simultaneously).
        let main_iters = solver_settings.iterations.max(1);
        for iter in 0..main_iters {
            run_pbik_iteration(
                &mut bodies,
                &eff_runtimes,
                solver_settings,
                iter,
                main_iters,
                root_body_idx,
                root_pos_locked,
                root_rot_locked,
            );
        }

        // Step 6: Reconstruct world positions/rotations and extract local rotations in root-to-leaf order.
        let mut out_world_pos: Vec<Vec3> = self.bones.iter().map(|b| b.world_position).collect();
        let mut out_world_rot: Vec<Quat> = self.bones.iter().map(|b| b.world_rotation).collect();

        for &idx in &topo_order {
            if !in_solved_branch[idx] {
                continue;
            }

            if !is_solved[idx] {
                if let Some(p) = self.bones[idx].parent.filter(|&p| p < n) {
                    out_world_pos[idx] = out_world_pos[p] + out_world_rot[p] * rest_local_pos[idx];
                    out_world_rot[idx] = (out_world_rot[p] * rest_local_rot[idx]).normalize();
                }
                continue;
            }

            if let Some(b_idx) = bone_to_body[idx] {
                let body = &bodies[b_idx];
                if !solver_settings.allow_stretch
                    && idx != root_idx
                    && let Some(p) = self.bones[idx].parent.filter(|&p| p < n)
                {
                    // Exact FK bone-length preservation from parent rotation.
                    out_world_pos[idx] = out_world_pos[p] + out_world_rot[p] * rest_local_pos[idx];
                } else {
                    out_world_pos[idx] = body.pos + body.rot * body.bone_local_offset;
                }
                out_world_rot[idx] = body.rot;
            } else if let Some(p) = self.bones[idx].parent.filter(|&p| p < n) {
                out_world_pos[idx] = out_world_pos[p] + out_world_rot[p] * rest_local_pos[idx];
                out_world_rot[idx] = (out_world_rot[p] * rest_local_rot[idx]).normalize();
            }

            // Apply effector pin rotation for leaf/target bones.
            for eff_rt in &eff_runtimes {
                if eff_rt.effector.bone_index == idx {
                    let pin_rot = eff_rt.effector.pin_rotation.clamp(0.0, 1.0);
                    if pin_rot > 1e-5 {
                        out_world_rot[idx] = out_world_rot[idx]
                            .slerp(eff_rt.goal_rot, pin_rot)
                            .normalize();
                    }
                }
            }
        }

        // Extract exact local positions and local rotations relative to parent world transform.
        let mut outputs = Vec::with_capacity(n);
        for i in 0..n {
            let (local_position, local_rotation) = match self.bones[i].parent.filter(|&p| p < n) {
                Some(p) => {
                    let p_inv = out_world_rot[p].inverse();
                    let lp = p_inv * (out_world_pos[i] - out_world_pos[p]);
                    let lr = (p_inv * out_world_rot[i]).normalize();
                    (lp, lr)
                }
                None => (out_world_pos[i], out_world_rot[i]),
            };
            outputs.push(PbikBoneOutput {
                world_position: out_world_pos[i],
                world_rotation: out_world_rot[i],
                local_position,
                local_rotation,
            });
        }
        outputs
    }

    fn build_children_list(&self) -> Vec<Vec<usize>> {
        let n = self.bones.len();
        let mut children = vec![Vec::new(); n];
        for (idx, b) in self.bones.iter().enumerate() {
            if let Some(p) = b.parent.filter(|&p| p < n) {
                children[p].push(idx);
            }
        }
        children
    }

    fn topological_order(&self, children: &[Vec<usize>]) -> Vec<usize> {
        let n = self.bones.len();
        let mut order = Vec::with_capacity(n);
        let mut visited = vec![false; n];
        let mut queue = VecDeque::new();
        for (idx, b) in self.bones.iter().enumerate() {
            if b.parent.is_none() || b.parent.is_some_and(|p| p >= n) {
                queue.push_back(idx);
                visited[idx] = true;
            }
        }
        while let Some(u) = queue.pop_front() {
            order.push(u);
            for &v in &children[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        for (idx, &seen) in visited.iter().enumerate() {
            if !seen {
                order.push(idx);
            }
        }
        order
    }

    fn infer_twist_axis(
        &self,
        bone_idx: usize,
        solved_children: &[usize],
        rest_local_pos: &[Vec3],
    ) -> Vec3 {
        let mut sum = Vec3::ZERO;
        for &c in solved_children {
            sum += rest_local_pos[c];
        }
        if sum.length_squared() > 1e-6 {
            return sum.normalize();
        }
        if rest_local_pos[bone_idx].length_squared() > 1e-6 {
            return rest_local_pos[bone_idx].normalize();
        }
        Vec3::Y
    }
}

fn chain_length_to_root(
    bones: &[PbikBoneInput],
    lengths: &[f32],
    start: usize,
    root: usize,
) -> f32 {
    let mut total = 0.0_f32;
    let mut cur = start;
    while cur != root {
        total += lengths[cur];
        let Some(p) = bones[cur].parent.filter(|&p| p < bones.len()) else {
            break;
        };
        cur = p;
    }
    total
}

fn hemisphere_positive(q: Quat) -> Quat {
    if q.w < 0.0 { -q } else { q }
}

/// Exact Swing-Twist decomposition of `q` around unit axis `axis`.
/// Returns `(swing, twist)` such that `swing * twist == q` (with `w >= 0`).
fn swing_twist_decompose(q: Quat, axis: Vec3) -> (Quat, Quat) {
    let q = hemisphere_positive(q.normalize());
    let u = axis.normalize_or(Vec3::Y);
    let v = Vec3::new(q.x, q.y, q.z);
    let proj = v.dot(u) * u;
    let twist_sq = proj.length_squared() + q.w * q.w;
    let twist = if twist_sq > 1e-10 {
        Quat::from_xyzw(proj.x, proj.y, proj.z, q.w).normalize()
    } else {
        Quat::IDENTITY
    };
    let swing = hemisphere_positive((q * twist.inverse()).normalize());
    (swing, twist)
}

/// Clamps local delta rotation `q_delta` (relative to reference local rotation) against `limit`.
fn clamp_joint_delta_rotation(q_delta: Quat, limit: PbikJointLimit, twist_axis: Vec3) -> Quat {
    let q_delta = hemisphere_positive(q_delta.normalize());
    match limit {
        PbikJointLimit::Free => q_delta,
        PbikJointLimit::Locked => Quat::IDENTITY,
        PbikJointLimit::Hinge {
            axis,
            min_rad,
            max_rad,
        } => {
            let a = axis.normalize_or(Vec3::X);
            let (lo, hi) = if min_rad <= max_rad {
                (min_rad, max_rad)
            } else {
                (max_rad, min_rad)
            };
            let (_, twist) = swing_twist_decompose(q_delta, a);
            let twist = hemisphere_positive(twist);
            let v = Vec3::new(twist.x, twist.y, twist.z);
            let sin_half = v.dot(a);
            let angle = 2.0 * sin_half.atan2(twist.w);
            let clamped = angle.clamp(lo, hi);
            Quat::from_axis_angle(a, clamped)
        }
        PbikJointLimit::Cone {
            swing_limit_rad,
            twist_limit_rad,
        } => {
            let u = twist_axis.normalize_or(Vec3::Y);
            let (swing, twist) = swing_twist_decompose(q_delta, u);

            // Clamp twist angle symmetrically in [-twist_limit_rad, +twist_limit_rad].
            let twist = hemisphere_positive(twist);
            let t_vec = Vec3::new(twist.x, twist.y, twist.z);
            let twist_angle = 2.0 * t_vec.dot(u).atan2(twist.w);
            let max_twist = twist_limit_rad.max(0.0);
            let clamped_twist = Quat::from_axis_angle(u, twist_angle.clamp(-max_twist, max_twist));

            // Clamp swing cone angle in [0, swing_limit_rad].
            let swing = hemisphere_positive(swing);
            let s_vec = Vec3::new(swing.x, swing.y, swing.z);
            let s_len = s_vec.length();
            let swing_angle = 2.0 * s_len.atan2(swing.w);
            let max_swing = swing_limit_rad.max(0.0);
            let clamped_swing = if swing_angle > max_swing && s_len > 1e-6 {
                Quat::from_axis_angle(s_vec / s_len, max_swing)
            } else {
                swing
            };

            (clamped_swing * clamped_twist).normalize()
        }
    }
}

fn best_fit_rotation_from_points(initial: &[Vec3], current: &[Vec3]) -> (Quat, Vec3, Vec3) {
    if initial.len() <= 1 || initial.len() != current.len() {
        let c0 = initial.first().copied().unwrap_or(Vec3::ZERO);
        let c1 = current.first().copied().unwrap_or(Vec3::ZERO);
        return (Quat::IDENTITY, c0, c1);
    }

    let inv_n = 1.0 / initial.len() as f32;
    let c_init = initial.iter().copied().sum::<Vec3>() * inv_n;
    let c_curr = current.iter().copied().sum::<Vec3>() * inv_n;

    // Accumulate cross-covariance rows for iterative polar extraction (Müller et al.).
    let mut dx = Vec3::ZERO;
    let mut dy = Vec3::ZERO;
    let mut dz = Vec3::ZERO;
    for (&p0, &p1) in initial.iter().zip(current.iter()) {
        let p = (p0 - c_init).normalize_or_zero();
        let q = (p1 - c_curr).normalize_or_zero();
        dx += Vec3::new(p.x * q.x, p.x * q.y, p.x * q.z);
        dy += Vec3::new(p.y * q.x, p.y * q.y, p.y * q.z);
        dz += Vec3::new(p.z * q.x, p.z * q.y, p.z * q.z);
    }

    let mut q = Quat::IDENTITY;
    for _ in 0..32 {
        let r = Mat3::from_quat(q);
        let col0 = r.x_axis;
        let col1 = r.y_axis;
        let col2 = r.z_axis;
        let num = col0.cross(dx) + col1.cross(dy) + col2.cross(dz);
        let den = (col0.dot(dx) + col1.dot(dy) + col2.dot(dz)).abs() + 1e-6;
        let omega = num / den;
        if omega.length() < 1e-5 {
            break;
        }
        q = (Quat::from_scaled_axis(omega) * q).normalize();
    }
    (q, c_init, c_curr)
}

fn apply_root_pre_pull(
    bodies: &mut [PbikBodyState],
    root_body_idx: usize,
    effectors: &[PbikEffectorRuntime],
    pos_alpha: f32,
    rot_alpha: f32,
) {
    let init_pts: Vec<Vec3> = effectors.iter().map(|e| e.orig_pos).collect();
    let goal_pts: Vec<Vec3> = effectors.iter().map(|e| e.goal_pos).collect();
    let (rot_delta, c_init, c_curr) = best_fit_rotation_from_points(&init_pts, &goal_pts);
    let pos_offset = (c_curr - c_init) * pos_alpha.clamp(0.0, 1.0);
    let rot_offset = Quat::IDENTITY
        .slerp(rot_delta, rot_alpha.clamp(0.0, 1.0))
        .normalize();

    let root_pos = bodies[root_body_idx].pos;
    let root_rot_inv = bodies[root_body_idx].rot.inverse();
    let new_root_pos = root_pos + pos_offset;
    let new_root_rot = (rot_offset * bodies[root_body_idx].rot).normalize();

    for body in bodies.iter_mut() {
        let rel_pos = root_rot_inv * (body.pos - root_pos);
        let rel_rot = root_rot_inv * body.rot;
        body.pos = new_root_pos + new_root_rot * rel_pos;
        body.rot = (new_root_rot * rel_rot).normalize();
    }
}

fn apply_preferred_angles(
    bodies: &mut [PbikBodyState],
    effectors: &[PbikEffectorRuntime],
    _bones: &[PbikBoneInput],
) {
    for eff in effectors {
        let Some(root_bi) = eff.chain_root_body_idx else {
            continue;
        };
        if eff.dist_to_chain_root_input <= 1e-5 {
            continue;
        }
        let root_pos =
            bodies[root_bi].pos + bodies[root_bi].rot * bodies[root_bi].bone_local_offset;
        let dist_curr = root_pos.distance(eff.goal_pos);
        if dist_curr >= eff.dist_to_chain_root_input {
            continue;
        }
        let squash = ((eff.dist_to_chain_root_input - dist_curr) / eff.dist_to_chain_root_input)
            .clamp(0.0, 1.0);
        let ease = (1.0 - (squash - 1.0) * (squash - 1.0)).max(0.0).sqrt();
        if ease < 1e-5 {
            continue;
        }
        for &bi in &eff.chain_body_indices {
            if bi == root_bi {
                continue;
            }
            if bodies[bi].setting.use_preferred_angles {
                let pref = bodies[bi].setting.preferred_angles * ease;
                let delta = Quat::from_euler(bevy_math::EulerRot::XYZ, pref.x, pref.y, pref.z);
                bodies[bi].rot = (bodies[bi].rot * delta).normalize();
            }
        }
    }
}

fn apply_pull_chain_alpha(
    bodies: &mut [PbikBodyState],
    effectors: &[PbikEffectorRuntime],
    global_pull_chain_alpha: f32,
    root_pos_locked: bool,
) {
    for eff in effectors {
        let Some(root_bi) = eff.chain_root_body_idx else {
            continue;
        };
        if eff.dist_to_chain_root_along_bones < 1e-5 {
            continue;
        }
        let alpha =
            (eff.effector.pull_chain_alpha * eff.effector.strength_alpha * global_pull_chain_alpha)
                .clamp(0.0, 1.0);
        if alpha < 1e-5 {
            continue;
        }

        let chain_start =
            bodies[root_bi].pos + bodies[root_bi].rot * bodies[root_bi].bone_local_offset;
        let cur_pin = bodies[eff.body_idx].pos + bodies[eff.body_idx].rot * eff.pin_local;
        let cur_vec = (cur_pin - chain_start).normalize_or_zero();
        let new_vec = (eff.goal_pos - chain_start).normalize_or_zero();
        if cur_vec.length_squared() < 1e-6 || new_vec.length_squared() < 1e-6 {
            continue;
        }

        let rot_between = Quat::from_rotation_arc(cur_vec, new_vec);
        let delta_rot = Quat::IDENTITY.slerp(rot_between, alpha).normalize();

        for &bi in &eff.chain_body_indices {
            if bodies[bi].inv_mass <= 0.0 || (bi == root_bi && root_pos_locked) {
                continue;
            }
            if bodies[bi].setting.position_stiffness < 0.999 {
                let rel = bodies[bi].pos - chain_start;
                bodies[bi].pos = chain_start + delta_rot * rel;
            }
            if bodies[bi].setting.rotation_stiffness < 0.999 {
                let stiff_scale = 1.0 - bodies[bi].setting.rotation_stiffness.clamp(0.0, 1.0);
                let step_rot = Quat::IDENTITY.slerp(delta_rot, stiff_scale).normalize();
                bodies[bi].rot = (step_rot * bodies[bi].rot).normalize();
            }
        }
    }
}

fn apply_body_rotation_push(
    body: &mut PbikBodyState,
    offset: Vec3,
    push: Vec3,
    over_relaxation: f32,
    max_angle_rad: f32,
) {
    if body.locked_by_sub_solve || body.inv_mass <= 0.0 {
        return;
    }
    let flex = (1.0 - body.setting.rotation_stiffness).clamp(0.0, 1.0);
    if flex <= 1e-5 {
        return;
    }
    let r2 = offset
        .length_squared()
        .max(body.char_len * body.char_len)
        .max(0.02);
    let mut omega = (flex * over_relaxation / r2) * offset.cross(push);
    let ang = omega.length();
    if ang > max_angle_rad && ang > 1e-6 {
        omega *= max_angle_rad / ang;
    }
    if omega.length_squared() > 1e-12 {
        body.rot = (Quat::from_scaled_axis(omega) * body.rot).normalize();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_pbik_iteration(
    bodies: &mut [PbikBodyState],
    effectors: &[PbikEffectorRuntime],
    settings: &PbikSolverSettings,
    iter: usize,
    max_iters: usize,
    root_body_idx: usize,
    root_pos_locked: bool,
    root_rot_locked: bool,
) {
    let inner_sweeps = 4_usize;
    let hard_snap = iter + 1 == max_iters;

    for _sweep in 0..inner_sweeps {
        // 1. Effector pin pulls.
        for eff in effectors {
            let strength = eff.effector.strength_alpha.clamp(0.0, 1.0);
            if strength <= 1e-6 {
                continue;
            }
            let b = &mut bodies[eff.body_idx];
            if b.locked_by_sub_solve {
                continue;
            }
            let offset = b.rot * eff.pin_local;
            let pin_world = b.pos + offset;
            let corr = (eff.goal_pos - pin_world) * strength;
            if !(eff.body_idx == root_body_idx && root_rot_locked) {
                apply_body_rotation_push(
                    b,
                    offset,
                    corr,
                    settings.over_relaxation,
                    settings.max_angle_per_iter_rad,
                );
            }
            if b.inv_mass > 0.0 && !(eff.body_idx == root_body_idx && root_pos_locked) {
                let new_offset = b.rot * eff.pin_local;
                let new_corr = (eff.goal_pos - (b.pos + new_offset)) * strength;
                b.pos += new_corr * settings.over_relaxation.clamp(1.0, 2.0);
            }
        }

        // 2. Leaf-to-root joint sweep (propagates distal pulls to torso & root).
        for b_idx in (0..bodies.len()).rev() {
            solve_joint_constraint_pair(
                bodies,
                b_idx,
                settings,
                root_body_idx,
                root_pos_locked,
                root_rot_locked,
            );
        }

        // 3. Root-to-leaf joint sweep + limit enforcement.
        for b_idx in 0..bodies.len() {
            solve_joint_constraint_pair(
                bodies,
                b_idx,
                settings,
                root_body_idx,
                root_pos_locked,
                root_rot_locked,
            );
            if let Some(a_idx) = bodies[b_idx].parent_body_idx {
                let (body_a, body_b) = split_pair_mut(bodies, a_idx, b_idx);
                if !body_b.locked_by_sub_solve {
                    enforce_joint_limit_pair(
                        body_a,
                        body_b,
                        false,
                        a_idx == root_body_idx && root_rot_locked,
                    );
                }
            }
        }
    }

    // 4. Final hard limit clamp & exact root-to-leaf stretch removal.
    if hard_snap {
        for b_idx in 0..bodies.len() {
            let Some(a_idx) = bodies[b_idx].parent_body_idx else {
                continue;
            };
            let (body_a, body_b) = split_pair_mut(bodies, a_idx, b_idx);
            if !body_b.locked_by_sub_solve {
                enforce_joint_limit_pair(
                    body_a,
                    body_b,
                    true,
                    a_idx == root_body_idx && root_rot_locked,
                );
            }
        }
    }

    if !settings.allow_stretch {
        let stretch_pct = ((iter + 1) as f32 / (max_iters as f32 * 0.5).max(1.0)).min(1.0);
        remove_stretch_root_to_leaf(bodies, stretch_pct);
    }
}

fn solve_joint_constraint_pair(
    bodies: &mut [PbikBodyState],
    b_idx: usize,
    settings: &PbikSolverSettings,
    root_body_idx: usize,
    root_pos_locked: bool,
    root_rot_locked: bool,
) {
    let Some(a_idx) = bodies[b_idx].parent_body_idx else {
        return;
    };
    let (body_a, body_b) = split_pair_mut(bodies, a_idx, b_idx);
    if body_a.locked_by_sub_solve && body_b.locked_by_sub_solve {
        return;
    }

    let wa = if body_a.locked_by_sub_solve || (a_idx == root_body_idx && root_pos_locked) {
        0.0
    } else {
        body_a.inv_mass * (1.0 - body_a.setting.position_stiffness).clamp(0.0, 1.0)
    };
    let wb = if body_b.locked_by_sub_solve {
        0.0
    } else {
        body_b.inv_mass * (1.0 - body_b.setting.position_stiffness).clamp(0.0, 1.0)
    };
    let w_sum = wa + wb;
    if w_sum <= 1e-8 {
        return;
    }

    let offset_a = body_a.rot * body_b.pin_local_to_parent;
    let offset_b = body_b.rot * body_b.pin_local_to_self;
    let pin_a = body_a.pos + offset_a;
    let pin_b = body_b.pos + offset_b;
    let corr = pin_b - pin_a;

    let corr_a = corr * (wa / w_sum);
    let corr_b = -corr * (wb / w_sum);

    if !(a_idx == root_body_idx && root_rot_locked) {
        apply_body_rotation_push(
            body_a,
            offset_a,
            corr_a,
            settings.over_relaxation,
            settings.max_angle_per_iter_rad,
        );
    }
    apply_body_rotation_push(
        body_b,
        offset_b,
        corr_b,
        settings.over_relaxation,
        settings.max_angle_per_iter_rad,
    );

    body_a.pos += corr_a;
    body_b.pos += corr_b;
}

fn enforce_joint_limit_pair(
    body_a: &mut PbikBodyState,
    body_b: &mut PbikBodyState,
    hard_snap: bool,
    a_rot_locked: bool,
) {
    if matches!(body_b.setting.limit, PbikJointLimit::Free) {
        return;
    }

    let q_local = (body_a.rot.inverse() * body_b.rot).normalize();
    let q_delta = (body_b.ref_local_rot.inverse() * q_local).normalize();
    let q_clamped = clamp_joint_delta_rotation(q_delta, body_b.setting.limit, body_b.twist_axis);
    let q_target_b = (body_a.rot * body_b.ref_local_rot * q_clamped).normalize();

    if hard_snap {
        body_b.rot = q_target_b;
        return;
    }

    let flex_a = if a_rot_locked || body_a.inv_mass <= 0.0 {
        0.0
    } else {
        (1.0 - body_a.setting.rotation_stiffness).clamp(0.0, 1.0)
    };
    let flex_b = if body_b.inv_mass <= 0.0 {
        0.0
    } else {
        (1.0 - body_b.setting.rotation_stiffness).clamp(0.0, 1.0)
    };
    let flex_sum = flex_a + flex_b;
    if flex_sum <= 1e-6 {
        return;
    }

    // Share constraint reaction across parent/child proportionally to rotational compliance.
    let err_b = hemisphere_positive((q_target_b * body_b.rot.inverse()).normalize());
    let frac_b = (flex_b / flex_sum).clamp(0.0, 1.0);
    let frac_a = (flex_a / flex_sum).clamp(0.0, 1.0);
    let step_b = Quat::IDENTITY.slerp(err_b, frac_b).normalize();
    let step_a = Quat::IDENTITY
        .slerp(err_b.inverse(), frac_a * 0.5)
        .normalize();
    body_b.rot = (step_b * body_b.rot).normalize();
    if flex_a > 1e-5 {
        body_a.rot = (step_a * body_a.rot).normalize();
    }
}

fn remove_stretch_root_to_leaf(bodies: &mut [PbikBodyState], percent: f32) {
    for b_idx in 0..bodies.len() {
        let Some(a_idx) = bodies[b_idx].parent_body_idx else {
            continue;
        };
        let (body_a, body_b) = split_pair_mut(bodies, a_idx, b_idx);
        let pin_a = body_a.pos + body_a.rot * body_b.pin_local_to_parent;
        let pin_b = body_b.pos + body_b.rot * body_b.pin_local_to_self;
        body_b.pos -= (pin_b - pin_a) * percent;
    }
}

fn split_pair_mut<T>(slice: &mut [T], a: usize, b: usize) -> (&mut T, &mut T) {
    debug_assert!(a != b && a < slice.len() && b < slice.len());
    if a < b {
        let (left, right) = slice.split_at_mut(b);
        (&mut left[a], &mut right[0])
    } else {
        let (left, right) = slice.split_at_mut(a);
        (&mut right[0], &mut left[b])
    }
}

// ============================================================================
// 2. ControlRigSpline — Centripetal Catmull-Rom + RMF + Spline-IK (#026)
// ============================================================================

/// Sample evaluated along a [`CatmullRomControlSpline`] with a Parallel Transport (RMF) frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplineIkSample {
    pub position: Vec3,
    pub tangent: Vec3,
    pub normal: Vec3,
    pub binormal: Vec3,
    pub arc_length: f32,
    pub u: f32,
}

impl SplineIkSample {
    /// Converts the sample frame (`tangent` = +Y aim or +X, `normal` = +Z up) into a world quaternion
    /// aligning local `primary_axis` with `tangent` and local `secondary_axis` with `normal`.
    pub fn orientation(&self, primary_axis: Vec3, secondary_axis: Vec3) -> Quat {
        orthonormal_frame_to_axes(self.tangent, self.normal, primary_axis, secondary_axis)
    }
}

/// Centripetal Catmull-Rom 3D curve with monotonic arc-length table and Parallel Transport
/// (Double-Reflection Rotation Minimizing Frames — zero Frenet-Serret gimbal flips).
///
/// Mirrors UE 5.9 `FControlRigSpline` (`ControlRigSplineTypes.h`), upgrading uniform Hermite
/// splines and fixed-up-vector cross products to cusp-free centripetal evaluation and RMF frames.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CatmullRomControlSpline {
    control_points: Vec<Vec3>,
    closed: bool,
    samples_per_segment: usize,
    initial_up_hint: Vec3,
    samples: Vec<SplineIkSample>,
    arc_lengths: Vec<f32>,
    total_length: f32,
}

impl CatmullRomControlSpline {
    /// Creates a new open centripetal Catmull-Rom spline with 24 samples per segment and `+Y` up hint.
    pub fn from_points(control_points: Vec<Vec3>) -> Self {
        Self::new(control_points, false, 24, Vec3::Y)
    }

    /// Creates a centripetal Catmull-Rom spline with explicit closure, LUT resolution, and initial up hint.
    pub fn new(
        control_points: Vec<Vec3>,
        closed: bool,
        samples_per_segment: usize,
        initial_up_hint: Vec3,
    ) -> Self {
        let mut spline = Self {
            control_points,
            closed,
            samples_per_segment: samples_per_segment.max(4),
            initial_up_hint: initial_up_hint.normalize_or(Vec3::Y),
            samples: Vec::new(),
            arc_lengths: Vec::new(),
            total_length: 0.0,
        };
        spline.rebuild_lut();
        spline
    }

    /// Replaces the control points and rebuilds the arc-length and RMF lookup tables.
    pub fn set_control_points(&mut self, control_points: Vec<Vec3>) {
        self.control_points = control_points;
        self.rebuild_lut();
    }

    /// Returns the total arc length of the spline.
    pub fn total_length(&self) -> f32 {
        self.total_length
    }

    /// Returns the monotonic cumulative arc-length lookup table entries.
    pub fn arc_lengths(&self) -> &[f32] {
        &self.arc_lengths
    }

    /// Returns all precomputed RMF samples along the spline.
    pub fn samples(&self) -> &[SplineIkSample] {
        &self.samples
    }

    /// Returns the number of curve segments.
    pub fn segment_count(&self) -> usize {
        let n = self.control_points.len();
        if n < 2 {
            0
        } else if self.closed {
            n
        } else {
            n - 1
        }
    }

    /// Evaluates the spline at arc-length distance `s` (clamped to `[0, total_length]`).
    pub fn sample_at_distance(&self, distance: f32) -> SplineIkSample {
        if self.samples.is_empty() {
            return SplineIkSample {
                position: self.control_points.first().copied().unwrap_or(Vec3::ZERO),
                tangent: Vec3::Z,
                normal: Vec3::Y,
                binormal: Vec3::X,
                arc_length: 0.0,
                u: 0.0,
            };
        }
        if self.samples.len() == 1 || self.total_length <= 1e-6 {
            return self.samples[0];
        }

        let s = distance.clamp(0.0, self.total_length);
        let idx = self
            .arc_lengths
            .partition_point(|&l| l < s)
            .saturating_sub(1)
            .min(self.samples.len() - 2);

        let l0 = self.arc_lengths[idx];
        let l1 = self.arc_lengths[idx + 1];
        let alpha = if l1 - l0 > 1e-7 {
            ((s - l0) / (l1 - l0)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let a = &self.samples[idx];
        let b = &self.samples[idx + 1];
        let pos = a.position.lerp(b.position, alpha);
        let tangent = a.tangent.lerp(b.tangent, alpha).normalize_or(a.tangent);
        // Transport normal smoothly across tangent interpolation and re-orthonormalize.
        let rot = Quat::from_rotation_arc(a.tangent, tangent);
        let mut normal = (rot * a.normal).lerp(b.normal, alpha);
        normal = (normal - tangent * normal.dot(tangent)).normalize_or(a.normal);
        let binormal = tangent.cross(normal).normalize_or(a.binormal);

        SplineIkSample {
            position: pos,
            tangent,
            normal,
            binormal,
            arc_length: s,
            u: a.u + (b.u - a.u) * alpha,
        }
    }

    /// Evaluates the spline at `distance`, extrapolating linearly along the end tangent if `distance > total_length`.
    pub fn sample_at_distance_unclamped(&self, distance: f32) -> SplineIkSample {
        if distance <= self.total_length || self.samples.is_empty() {
            return self.sample_at_distance(distance);
        }
        let end = *self.samples.last().unwrap();
        let extra = distance - self.total_length;
        SplineIkSample {
            position: end.position + end.tangent * extra,
            tangent: end.tangent,
            normal: end.normal,
            binormal: end.binormal,
            arc_length: distance,
            u: 1.0,
        }
    }

    fn segment_points(&self, seg_idx: usize) -> (Vec3, Vec3, Vec3, Vec3) {
        let pts = &self.control_points;
        let n = pts.len();
        if self.closed {
            let i1 = seg_idx % n;
            let i0 = (i1 + n - 1) % n;
            let i2 = (i1 + 1) % n;
            let i3 = (i1 + 2) % n;
            (pts[i0], pts[i1], pts[i2], pts[i3])
        } else {
            let p1 = pts[seg_idx];
            let p2 = pts[seg_idx + 1];
            let p0 = if seg_idx == 0 {
                p1 + (p1 - p2)
            } else {
                pts[seg_idx - 1]
            };
            let p3 = if seg_idx + 2 >= n {
                p2 + (p2 - p1)
            } else {
                pts[seg_idx + 2]
            };
            (p0, p1, p2, p3)
        }
    }

    fn evaluate_centripetal_segment(&self, seg_idx: usize, u: f32) -> (Vec3, Vec3) {
        let (p0, p1, p2, p3) = self.segment_points(seg_idx);
        const ALPHA: f32 = 0.5; // Centripetal Catmull-Rom
        let dt01 = p0.distance(p1).powf(ALPHA).max(1e-5);
        let dt12 = p1.distance(p2).powf(ALPHA).max(1e-5);
        let dt23 = p2.distance(p3).powf(ALPHA).max(1e-5);

        let t0 = 0.0_f32;
        let t1 = t0 + dt01;
        let t2 = t1 + dt12;
        let t3 = t2 + dt23;
        let t = t1 + u.clamp(0.0, 1.0) * (t2 - t1);

        let a1 = ((t1 - t) / (t1 - t0)) * p0 + ((t - t0) / (t1 - t0)) * p1;
        let a2 = ((t2 - t) / (t2 - t1)) * p1 + ((t - t1) / (t2 - t1)) * p2;
        let a3 = ((t3 - t) / (t3 - t2)) * p2 + ((t - t2) / (t3 - t2)) * p3;

        let da1 = (p1 - p0) / (t1 - t0);
        let da2 = (p2 - p1) / (t2 - t1);
        let da3 = (p3 - p2) / (t3 - t2);

        let b1 = ((t2 - t) / (t2 - t0)) * a1 + ((t - t0) / (t2 - t0)) * a2;
        let b2 = ((t3 - t) / (t3 - t1)) * a2 + ((t - t1) / (t3 - t1)) * a3;

        let db1 =
            (a2 - a1) / (t2 - t0) + ((t2 - t) / (t2 - t0)) * da1 + ((t - t0) / (t2 - t0)) * da2;
        let db2 =
            (a3 - a2) / (t3 - t1) + ((t3 - t) / (t3 - t1)) * da2 + ((t - t1) / (t3 - t1)) * da3;

        let pos = ((t2 - t) / (t2 - t1)) * b1 + ((t - t1) / (t2 - t1)) * b2;
        let deriv =
            (b2 - b1) / (t2 - t1) + ((t2 - t) / (t2 - t1)) * db1 + ((t - t1) / (t2 - t1)) * db2;
        let tangent = if deriv.length_squared() > 1e-10 {
            deriv.normalize()
        } else {
            (p2 - p1).normalize_or(Vec3::Z)
        };
        (pos, tangent)
    }

    fn rebuild_lut(&mut self) {
        self.samples.clear();
        self.arc_lengths.clear();
        self.total_length = 0.0;

        let num_segments = self.segment_count();
        if num_segments == 0 {
            return;
        }

        let total_samples = num_segments * self.samples_per_segment + 1;
        let mut raw_pos = Vec::with_capacity(total_samples);
        let mut raw_tan = Vec::with_capacity(total_samples);
        let mut raw_u = Vec::with_capacity(total_samples);

        for seg in 0..num_segments {
            let start_step = if seg == 0 { 0 } else { 1 };
            for step in start_step..=self.samples_per_segment {
                let u_local = step as f32 / self.samples_per_segment as f32;
                let u_global = (seg as f32 + u_local) / num_segments as f32;
                let (pos, tan) = self.evaluate_centripetal_segment(seg, u_local);
                raw_pos.push(pos);
                raw_tan.push(tan);
                raw_u.push(u_global);
            }
        }

        // Initial orthonormal frame orthogonal to `raw_tan[0]`.
        let t0 = raw_tan[0];
        let mut hint = self.initial_up_hint;
        if t0.cross(hint).length_squared() < 1e-6 {
            hint = if t0.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        }
        let mut r = (hint - t0 * hint.dot(t0)).normalize_or(Vec3::Y);
        let mut s_vec = t0.cross(r).normalize_or(Vec3::X);

        let mut accum_len = 0.0_f32;
        self.samples.push(SplineIkSample {
            position: raw_pos[0],
            tangent: t0,
            normal: r,
            binormal: s_vec,
            arc_length: 0.0,
            u: raw_u[0],
        });
        self.arc_lengths.push(0.0);

        // Wang et al. Double Reflection Parallel Transport RMF across all samples.
        for i in 1..raw_pos.len() {
            let x0 = raw_pos[i - 1];
            let x1 = raw_pos[i];
            let t_prev = raw_tan[i - 1];
            let t_curr = raw_tan[i];
            let seg_len = x1.distance(x0);
            accum_len += seg_len;

            let v1 = x1 - x0;
            let c1 = v1.length_squared();
            if c1 > 1e-10 {
                let r_l = r - (2.0 / c1) * v1.dot(r) * v1;
                let t_l = t_prev - (2.0 / c1) * v1.dot(t_prev) * v1;
                let v2 = t_curr - t_l;
                let c2 = v2.length_squared();
                r = if c2 > 1e-10 {
                    r_l - (2.0 / c2) * v2.dot(r_l) * v2
                } else {
                    r_l
                };
            } else {
                let dq = Quat::from_rotation_arc(t_prev, t_curr);
                r = dq * r;
            }
            r = (r - t_curr * r.dot(t_curr)).normalize_or(r);
            s_vec = t_curr.cross(r).normalize_or(s_vec);

            self.arc_lengths.push(accum_len);
            self.samples.push(SplineIkSample {
                position: x1,
                tangent: t_curr,
                normal: r,
                binormal: s_vec,
                arc_length: accum_len,
                u: raw_u[i],
            });
        }
        self.total_length = accum_len;
    }
}

/// Bone-length alignment behavior for [`SplineIkChainSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Default)]
pub enum SplineFitAlignment {
    /// Preserves exact input bone lengths (`scale = 1.0`), extending tangentially if longer than spline.
    #[default]
    PreserveLengths,
    /// Uniformly scales bone lengths so the entire chain spans the full spline arc length.
    StretchToCurve,
    /// Applies an explicit squash-and-stretch multiplier (`> 0.0`) to all bone lengths.
    SquashStretch(f32),
}

/// Configuration for fitting an N-bone chain onto a [`CatmullRomControlSpline`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplineIkSettings {
    /// Controls bone length preservation vs. curve-fitting stretch/squash.
    pub alignment: SplineFitAlignment,
    /// Roll twist (radians) applied at the chain root (`t = 0.0`).
    pub start_roll_rad: f32,
    /// Roll twist (radians) applied at the chain tip (`t = 1.0`).
    pub end_roll_rad: f32,
    /// Local bone axis aimed down the chain toward the next joint (default `+Y`).
    pub primary_axis: Vec3,
    /// Local bone up/normal axis aligned with the RMF frame (default `+Z`).
    pub secondary_axis: Vec3,
}

impl Default for SplineIkSettings {
    fn default() -> Self {
        Self {
            alignment: SplineFitAlignment::PreserveLengths,
            start_roll_rad: 0.0,
            end_roll_rad: 0.0,
            primary_axis: Vec3::Y,
            secondary_axis: Vec3::Z,
        }
    }
}

/// Solved transform for a single bone along a spline chain.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplineIkBoneTransform {
    pub position: Vec3,
    pub rotation: Quat,
    pub tangent: Vec3,
    pub normal: Vec3,
    pub roll_rad: f32,
    pub arc_distance: f32,
}

/// Full output of [`SplineIkChainSolver::solve_chain`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplineIkSolution {
    pub bones: Vec<SplineIkBoneTransform>,
    pub tip_position: Vec3,
    pub applied_scale: f32,
}

/// Solves N-bone spine, tail, tentacle, rope, and dragon-neck spline IK chains.
///
/// Mirrors UE 5.9 `FRigUnit_FitChainToSplineCurve` (`ControlRigSplineUnits.cpp`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SplineIkChainSolver;

impl SplineIkChainSolver {
    /// Places `bone_lengths.len()` sequential bones along `spline` while preserving exact
    /// Euclidean chord lengths (scaled by `settings.alignment`) and distributing twist via RMF.
    pub fn solve_chain(
        spline: &CatmullRomControlSpline,
        bone_lengths: &[f32],
        settings: &SplineIkSettings,
    ) -> SplineIkSolution {
        if bone_lengths.is_empty() || spline.samples().is_empty() {
            return SplineIkSolution {
                bones: Vec::new(),
                tip_position: Vec3::ZERO,
                applied_scale: 1.0,
            };
        }

        let total_chain_len: f32 = bone_lengths.iter().copied().map(|l| l.max(1e-5)).sum();
        let scale = match settings.alignment {
            SplineFitAlignment::PreserveLengths => 1.0,
            SplineFitAlignment::StretchToCurve => {
                if total_chain_len > 1e-5 {
                    spline.total_length() / total_chain_len
                } else {
                    1.0
                }
            }
            SplineFitAlignment::SquashStretch(f) => f.max(1e-4),
        };

        let n = bone_lengths.len();
        let mut joint_positions = Vec::with_capacity(n + 1);
        let mut joint_distances = Vec::with_capacity(n + 1);
        let start_sample = spline.sample_at_distance(0.0);
        joint_positions.push(start_sample.position);
        joint_distances.push(0.0);

        let samples = spline.samples();
        let arc_lengths = spline.arc_lengths();
        let mut s_cursor = 0.0_f32;
        let mut idx_cursor = 0_usize;

        for &raw_len in bone_lengths {
            let target_len = (raw_len * scale).max(1e-5);
            let p_prev = *joint_positions.last().unwrap();

            // Advance monotonically along the spline until Euclidean distance >= target_len.
            while idx_cursor + 1 < samples.len()
                && samples[idx_cursor].position.distance(p_prev) < target_len
            {
                idx_cursor += 1;
            }

            let next_s =
                if samples[idx_cursor].position.distance(p_prev) >= target_len && idx_cursor > 0 {
                    let mut lo = arc_lengths[idx_cursor - 1].max(s_cursor);
                    let mut hi = arc_lengths[idx_cursor];
                    for _ in 0..18 {
                        let mid = 0.5 * (lo + hi);
                        let pos_mid = spline.sample_at_distance(mid).position;
                        if pos_mid.distance(p_prev) < target_len {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    0.5 * (lo + hi)
                } else {
                    // Past end of spline: exact ray-sphere intersection along end tangent.
                    let end = samples.last().unwrap();
                    let delta = end.position - p_prev;
                    let b = delta.dot(end.tangent);
                    let c = delta.length_squared() - target_len * target_len;
                    let disc = (b * b - c).max(0.0);
                    let extra = (-b + disc.sqrt()).max(0.0);
                    spline.total_length() + extra
                };

            let next_sample = spline.sample_at_distance_unclamped(next_s);
            let dir = (next_sample.position - p_prev).normalize_or(next_sample.tangent);
            joint_positions.push(p_prev + dir * target_len);
            joint_distances.push(next_s);
            s_cursor = next_s;
        }

        // Compute orientations by transporting the spline RMF normal onto each chord direction,
        // then applying smooth roll interpolation `start_roll_rad -> end_roll_rad`.
        let mut bones = Vec::with_capacity(n);
        let mut accum_chain = 0.0_f32;
        let denom = (total_chain_len * scale).max(1e-5);

        for i in 0..n {
            let p0 = joint_positions[i];
            let p1 = joint_positions[i + 1];
            let chord_dir = (p1 - p0).normalize_or(Vec3::Y);
            let sample = spline.sample_at_distance_unclamped(joint_distances[i]);

            let align_rot = Quat::from_rotation_arc(sample.tangent, chord_dir);
            let transported_normal = (align_rot * sample.normal).normalize_or(sample.normal);
            let ortho_normal = (transported_normal - chord_dir * transported_normal.dot(chord_dir))
                .normalize_or(transported_normal);

            let t = (accum_chain / denom).clamp(0.0, 1.0);
            let roll =
                settings.start_roll_rad + (settings.end_roll_rad - settings.start_roll_rad) * t;
            let roll_quat = Quat::from_axis_angle(chord_dir, roll);
            let rolled_normal = (roll_quat * ortho_normal).normalize_or(ortho_normal);

            let rotation = orthonormal_frame_to_axes(
                chord_dir,
                rolled_normal,
                settings.primary_axis,
                settings.secondary_axis,
            );

            bones.push(SplineIkBoneTransform {
                position: p0,
                rotation,
                tangent: chord_dir,
                normal: rolled_normal,
                roll_rad: roll,
                arc_distance: joint_distances[i],
            });
            accum_chain += (bone_lengths[i] * scale).max(1e-5);
        }

        SplineIkSolution {
            bones,
            tip_position: *joint_positions.last().unwrap(),
            applied_scale: scale,
        }
    }
}

/// Builds a rotation quaternion aligning `primary_axis` to `target_primary` and
/// `secondary_axis` to `target_secondary` (orthogonalized against `target_primary`).
fn orthonormal_frame_to_axes(
    target_primary: Vec3,
    target_secondary: Vec3,
    primary_axis: Vec3,
    secondary_axis: Vec3,
) -> Quat {
    let p_src = primary_axis.normalize_or(Vec3::Y);
    let s_src_raw = secondary_axis.normalize_or(Vec3::Z);
    let s_src = (s_src_raw - p_src * s_src_raw.dot(p_src)).normalize_or_zero();
    let s_src = if s_src.length_squared() < 1e-6 {
        let alt = if p_src.z.abs() < 0.9 {
            Vec3::Z
        } else {
            Vec3::X
        };
        p_src.cross(alt).normalize()
    } else {
        s_src
    };
    let b_src = p_src.cross(s_src).normalize();

    let p_dst = target_primary.normalize_or(Vec3::Y);
    let s_dst = (target_secondary - p_dst * target_secondary.dot(p_dst)).normalize_or_zero();
    let s_dst = if s_dst.length_squared() < 1e-6 {
        let alt = if p_dst.z.abs() < 0.9 {
            Vec3::Z
        } else {
            Vec3::X
        };
        p_dst.cross(alt).normalize()
    } else {
        s_dst
    };
    let b_dst = p_dst.cross(s_dst).normalize();

    let m_src = Mat3::from_cols(p_src, s_src, b_src);
    let m_dst = Mat3::from_cols(p_dst, s_dst, b_dst);
    Quat::from_mat3(&(m_dst * m_src.transpose())).normalize()
}

// ============================================================================
// 3. ControlRigDynamics — Secondary Bone Inertia Spring Chain (#027)
// ============================================================================

/// Configuration for one link in a [`ControlRigSpringChain`].
///
/// Mirrors UE 5.9 `FRigUnit_SpringInterpV2` & `RigParticleSimulation::FParticleTarget`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpringBoneConfig {
    /// Segment length in meters.
    pub length: f32,
    /// Rest bone aim direction in parent local frame.
    pub rest_local_dir: Vec3,
    /// Undamped natural oscillation frequency in Hz (`> 0.0`).
    pub frequency_hz: f32,
    /// Damping ratio (`< 1.0` under-damped bounce, `1.0` critically damped, `> 1.0` over-damped).
    pub damping_ratio: f32,
    /// Maximum allowed deviation cone half-angle (radians) from rest direction.
    pub cone_limit_rad: f32,
    /// World gravity multiplier (`1.0` = normal gravity).
    pub gravity_scale: f32,
}

impl Default for SpringBoneConfig {
    fn default() -> Self {
        Self {
            length: 0.15,
            rest_local_dir: Vec3::NEG_Y,
            frequency_hz: 4.5,
            damping_ratio: 0.75,
            cone_limit_rad: 60.0_f32.to_radians(),
            gravity_scale: 1.0,
        }
    }
}

/// Runtime world-space state for one link in [`ControlRigSpringChain`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpringBoneState {
    pub world_position: Vec3,
    pub world_velocity: Vec3,
    pub world_rotation: Quat,
}

/// Critically/under-damped world-space inertia spring chain for ponytails, antennae,
/// weapon holsters, and scabbards with angular cone clamping and exact segment lengths.
///
/// Mirrors UE 5.9 `ControlRigDynamics` (`RigParticleSimulation.h`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ControlRigSpringChain {
    configs: Vec<SpringBoneConfig>,
    states: Vec<SpringBoneState>,
}

impl ControlRigSpringChain {
    /// Initializes a spring chain resting from `root_pos` and `root_rot` along each link's `rest_local_dir`.
    pub fn new(configs: Vec<SpringBoneConfig>, root_pos: Vec3, root_rot: Quat) -> Self {
        let root_rot = root_rot.normalize();
        let mut states = Vec::with_capacity(configs.len());
        let mut cur_pos = root_pos;
        for cfg in &configs {
            let dir = (root_rot * cfg.rest_local_dir.normalize_or(Vec3::NEG_Y)).normalize();
            cur_pos += dir * cfg.length.max(1e-4);
            states.push(SpringBoneState {
                world_position: cur_pos,
                world_velocity: Vec3::ZERO,
                world_rotation: root_rot,
            });
        }
        Self { configs, states }
    }

    /// Returns the current simulated link states.
    pub fn states(&self) -> &[SpringBoneState] {
        &self.states
    }

    /// Returns the link configurations.
    pub fn configs(&self) -> &[SpringBoneConfig] {
        &self.configs
    }

    /// Advances the spring chain by `dt` seconds given the character attachment transform,
    /// gravity acceleration vector, and optional world-space wind/external acceleration.
    pub fn step(
        &mut self,
        root_pos: Vec3,
        root_rot: Quat,
        dt: f32,
        gravity: Vec3,
        external_accel: Vec3,
    ) {
        if dt <= 1e-6 || self.configs.is_empty() {
            return;
        }
        let substeps = ((dt / (1.0 / 120.0)).ceil() as usize).clamp(1, 8);
        let sub_dt = dt / substeps as f32;
        let root_rot = root_rot.normalize();

        for _ in 0..substeps {
            let mut parent_pos = root_pos;
            let mut parent_rot = root_rot;

            for i in 0..self.configs.len() {
                let cfg = self.configs[i];
                let len = cfg.length.max(1e-4);
                let rest_local = cfg.rest_local_dir.normalize_or(Vec3::NEG_Y);
                let target_dir = (parent_rot * rest_local).normalize();
                let target_pos = parent_pos + target_dir * len;

                let omega = (2.0 * std::f32::consts::PI * cfg.frequency_hz.max(0.05)).max(0.1);
                let zeta = cfg.damping_ratio.max(0.01);
                let accel_ext = gravity * cfg.gravity_scale + external_accel;
                // Equilibrium shifted slightly by gravity/wind divided by omega^2.
                let eq_pos = target_pos + accel_ext / (omega * omega);

                let x0 = self.states[i].world_position - eq_pos;
                let v0 = self.states[i].world_velocity;
                let (x1, v1) = analytical_damped_spring_step(x0, v0, omega, zeta, sub_dt);

                let mut pos = eq_pos + x1;
                let mut vel = v1;

                // Angular cone clamping relative to `target_dir` around `parent_pos`.
                let mut offset = pos - parent_pos;
                if offset.length_squared() < 1e-10 {
                    offset = target_dir * len;
                }
                let mut dir = offset.normalize();
                let max_cone = cfg.cone_limit_rad.clamp(0.0, std::f32::consts::PI);
                let cos_angle = dir.dot(target_dir).clamp(-1.0, 1.0);
                let angle = cos_angle.acos();
                if angle > max_cone {
                    let rot_axis = target_dir.cross(dir);
                    if rot_axis.length_squared() > 1e-10 {
                        let axis = rot_axis.normalize();
                        dir = (Quat::from_axis_angle(axis, max_cone) * target_dir).normalize();
                        // Remove outward radial velocity exceeding the cone wall.
                        let tangent_out = axis.cross(dir).normalize_or_zero();
                        let out_speed = vel.dot(tangent_out);
                        if out_speed > 0.0 {
                            vel -= tangent_out * out_speed;
                        }
                    } else {
                        dir = target_dir;
                    }
                }

                // Exact segment length projection.
                pos = parent_pos + dir * len;
                let radial_vel = vel.dot(dir);
                vel -= dir * radial_vel;

                let link_rot = (Quat::from_rotation_arc(target_dir, dir) * parent_rot).normalize();
                self.states[i].world_position = pos;
                self.states[i].world_velocity = vel;
                self.states[i].world_rotation = link_rot;

                parent_pos = pos;
                parent_rot = link_rot;
            }
        }
    }
}

/// Closed-form analytical solution of `x'' + 2*zeta*omega*x' + omega^2*x = 0`.
fn analytical_damped_spring_step(
    x0: Vec3,
    v0: Vec3,
    omega: f32,
    zeta: f32,
    dt: f32,
) -> (Vec3, Vec3) {
    if (zeta - 1.0).abs() < 1e-4 {
        // Critically damped
        let e = (-omega * dt).exp();
        let c2 = v0 + omega * x0;
        let x1 = (x0 + c2 * dt) * e;
        let v1 = (c2 - omega * (x0 + c2 * dt)) * e;
        (x1, v1)
    } else if zeta < 1.0 {
        // Under-damped
        let wd = omega * (1.0 - zeta * zeta).sqrt();
        let e = (-zeta * omega * dt).exp();
        let (sin_wd, cos_wd) = (wd * dt).sin_cos();
        let c1 = x0;
        let c2 = (v0 + zeta * omega * x0) / wd;
        let x1 = e * (c1 * cos_wd + c2 * sin_wd);
        let v1 =
            e * ((wd * c2 - zeta * omega * c1) * cos_wd - (wd * c1 + zeta * omega * c2) * sin_wd);
        (x1, v1)
    } else {
        // Over-damped
        let sq = (zeta * zeta - 1.0).sqrt();
        let r1 = -omega * (zeta - sq);
        let r2 = -omega * (zeta + sq);
        let denom = r1 - r2;
        let c1 = (v0 - r2 * x0) / denom;
        let c2 = (r1 * x0 - v0) / denom;
        let e1 = (r1 * dt).exp();
        let e2 = (r2 * dt).exp();
        let x1 = c1 * e1 + c2 * e2;
        let v1 = c1 * r1 * e1 + c2 * r2 * e2;
        (x1, v1)
    }
}

// ============================================================================
// 4. DeformerGraph Dual-Quaternion Skinning, Morph Compression & FFD (#029-#036)
// ============================================================================

/// Rigid-body Dual Quaternion $\hat{q} = q_r + \epsilon q_d$ for volume-preserving skinning.
///
/// Mirrors UE 5.9 `DeformerGraph` (`DG_Function_DualQuatSkin`, Item `#030`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DualQuatSkin {
    /// Real (rotation) quaternion component.
    pub real: Quat,
    /// Dual (translation-screw) quaternion component (`0.5 * pure_t * real`).
    pub dual: Quat,
}

impl Default for DualQuatSkin {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl DualQuatSkin {
    /// Identity rigid transform dual quaternion.
    pub const IDENTITY: Self = Self {
        real: Quat::IDENTITY,
        dual: Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
    };

    /// Constructs a unit dual quaternion from rotation `rot` and translation `translation`.
    pub fn from_rotation_translation(rot: Quat, translation: Vec3) -> Self {
        let q_r = rot.normalize();
        let t_quat = Quat::from_xyzw(translation.x, translation.y, translation.z, 0.0);
        let q_d = (t_quat * q_r) * 0.5;
        Self {
            real: q_r,
            dual: q_d,
        }
    }

    /// Constructs a unit dual quaternion from a rigid `Mat4` (ignoring non-uniform scale).
    pub fn from_mat4(m: Mat4) -> Self {
        let (_, rot, trans) = m.to_scale_rotation_translation();
        Self::from_rotation_translation(rot, trans)
    }

    /// Extracts unit dual quaternions for every bone in a [`Skeleton3D`] (`global_pose * inverse_bind`).
    pub fn from_skeleton_3d(skeleton: &mut Skeleton3D) -> Vec<Self> {
        skeleton
            .compute_skin_matrices()
            .into_iter()
            .map(Self::from_mat4)
            .collect()
    }

    /// Returns the negated dual quaternion (`-q_r, -q_d`), representing the identical rigid transform.
    #[inline]
    pub fn negated(self) -> Self {
        Self {
            real: -self.real,
            dual: -self.dual,
        }
    }

    /// Normalizes a blended dual quaternion onto the unit dual quaternion manifold
    /// (`||q_r|| == 1` and `dot(q_r, q_d) == 0`).
    pub fn normalize(self) -> Self {
        let len = self.real.length();
        if len <= 1e-8 {
            return Self::IDENTITY;
        }
        let inv = 1.0 / len;
        let q_r = self.real * inv;
        let q_d = self.dual * inv;
        // Orthogonalize dual part against real part (Plücker rigid-screw condition).
        let dot_rd = q_r.dot(q_d);
        let q_d_ortho = Quat::from_xyzw(
            q_d.x - dot_rd * q_r.x,
            q_d.y - dot_rd * q_r.y,
            q_d.z - dot_rd * q_r.z,
            q_d.w - dot_rd * q_r.w,
        );
        Self {
            real: q_r,
            dual: q_d_ortho,
        }
    }

    /// Extracts `(rotation, translation)` from this dual quaternion.
    pub fn to_rotation_translation(self) -> (Quat, Vec3) {
        let norm = self.normalize();
        let t_quat = (norm.dual * norm.real.conjugate()) * 2.0;
        (norm.real, Vec3::new(t_quat.x, t_quat.y, t_quat.z))
    }

    /// Transforms a 3D point by this dual quaternion.
    #[inline]
    pub fn transform_point(self, point: Vec3) -> Vec3 {
        let (rot, trans) = self.to_rotation_translation();
        rot * point + trans
    }

    /// Rotates and normalizes a surface normal by this dual quaternion.
    #[inline]
    pub fn transform_normal(self, normal: Vec3) -> Vec3 {
        let rot = self.real.normalize();
        (rot * normal).normalize_or_zero()
    }

    /// Blends an arbitrary list of `(DualQuatSkin, weight)` pairs using antipodal hemisphere
    /// alignment (`dot(q_ref_r, q_i_r) < 0 => -q_i`) and Dual-Quaternion Linear Blending (DLB).
    pub fn blend(influences: &[(DualQuatSkin, f32)]) -> Self {
        let mut ref_real: Option<Quat> = None;
        let mut sum_r = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
        let mut sum_d = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
        let mut total_w = 0.0_f32;

        for &(dq, w) in influences {
            if w <= 1e-7 {
                continue;
            }
            let r0 = *ref_real.get_or_insert(dq.real);
            let sign = if r0.dot(dq.real) < 0.0 { -1.0 } else { 1.0 };
            let sw = w * sign;
            sum_r = Quat::from_xyzw(
                sum_r.x + dq.real.x * sw,
                sum_r.y + dq.real.y * sw,
                sum_r.z + dq.real.z * sw,
                sum_r.w + dq.real.w * sw,
            );
            sum_d = Quat::from_xyzw(
                sum_d.x + dq.dual.x * sw,
                sum_d.y + dq.dual.y * sw,
                sum_d.z + dq.dual.z * sw,
                sum_d.w + dq.dual.w * sw,
            );
            total_w += w;
        }

        if total_w <= 1e-7 {
            return Self::IDENTITY;
        }

        Self {
            real: sum_r,
            dual: sum_d,
        }
        .normalize()
    }
}

/// Skinned vertex input supporting up to 4 bone influences.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkinVertexInput {
    pub position: Vec3,
    pub normal: Vec3,
    pub bone_indices: [u16; 4],
    pub bone_weights: [f32; 4],
}

/// Deformed vertex position and normal output.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeformedVertexOutput {
    pub position: Vec3,
    pub normal: Vec3,
}

/// Evaluates volume-preserving Dual-Quaternion Skinning over a vertex batch with antipodal
/// hemisphere alignment.
pub fn evaluate_dqs_vertex_batch(
    vertices: &[SkinVertexInput],
    bone_dqs: &[DualQuatSkin],
) -> Vec<DeformedVertexOutput> {
    let mut out = Vec::with_capacity(vertices.len());
    evaluate_dqs_vertex_batch_into(vertices, bone_dqs, &mut out);
    out
}

/// Zero-allocation variant of [`evaluate_dqs_vertex_batch`].
pub fn evaluate_dqs_vertex_batch_into(
    vertices: &[SkinVertexInput],
    bone_dqs: &[DualQuatSkin],
    out: &mut Vec<DeformedVertexOutput>,
) {
    out.clear();
    out.reserve(vertices.len());

    for v in vertices {
        let mut ref_real: Option<Quat> = None;
        let mut sum_r = [0.0_f32; 4];
        let mut sum_d = [0.0_f32; 4];
        let mut total_w = 0.0_f32;

        for slot in 0..4 {
            let w = v.bone_weights[slot];
            let b_idx = usize::from(v.bone_indices[slot]);
            if w <= 1e-7 || b_idx >= bone_dqs.len() {
                continue;
            }
            let dq = bone_dqs[b_idx];
            let r0 = *ref_real.get_or_insert(dq.real);
            let sign = if r0.dot(dq.real) < 0.0 { -1.0 } else { 1.0 };
            let sw = w * sign;
            sum_r[0] += dq.real.x * sw;
            sum_r[1] += dq.real.y * sw;
            sum_r[2] += dq.real.z * sw;
            sum_r[3] += dq.real.w * sw;
            sum_d[0] += dq.dual.x * sw;
            sum_d[1] += dq.dual.y * sw;
            sum_d[2] += dq.dual.z * sw;
            sum_d[3] += dq.dual.w * sw;
            total_w += w;
        }

        if total_w <= 1e-7 {
            out.push(DeformedVertexOutput {
                position: v.position,
                normal: v.normal.normalize_or_zero(),
            });
            continue;
        }

        let blended = DualQuatSkin {
            real: Quat::from_xyzw(sum_r[0], sum_r[1], sum_r[2], sum_r[3]),
            dual: Quat::from_xyzw(sum_d[0], sum_d[1], sum_d[2], sum_d[3]),
        }
        .normalize();

        out.push(DeformedVertexOutput {
            position: blended.transform_point(v.position),
            normal: blended.transform_normal(v.normal),
        });
    }
}

/// Evaluates classical Linear Blend Skinning (LBS) for side-by-side comparison and tests.
pub fn evaluate_lbs_vertex_batch(
    vertices: &[SkinVertexInput],
    bone_matrices: &[Mat4],
) -> Vec<DeformedVertexOutput> {
    vertices
        .iter()
        .map(|v| {
            let mut blended = Mat4::ZERO;
            let mut total_w = 0.0_f32;
            for slot in 0..4 {
                let w = v.bone_weights[slot];
                let b_idx = usize::from(v.bone_indices[slot]);
                if w <= 1e-7 || b_idx >= bone_matrices.len() {
                    continue;
                }
                blended += bone_matrices[b_idx] * w;
                total_w += w;
            }
            if total_w <= 1e-7 {
                return DeformedVertexOutput {
                    position: v.position,
                    normal: v.normal.normalize_or_zero(),
                };
            }
            let inv_w = 1.0 / total_w;
            let m = blended * inv_w;
            DeformedVertexOutput {
                position: m.transform_point3(v.position),
                normal: m.transform_vector3(v.normal).normalize_or_zero(),
            }
        })
        .collect()
}

/// Single quantized sparse vertex record inside a [`PackedMorphDeltaTarget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedMorphVertexDelta {
    pub vertex_index: u32,
    pub pos_delta_q: [i16; 3],
    pub normal_delta_q: [i16; 3],
}

/// Sparse quantized morph target storing only non-zero affected vertices with `i16` deltas.
///
/// Mirrors UE 5.9 `MorphTargets.usf` / `UOptimusMorphTargetDataInterface` (`#031`, `#036`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PackedMorphDeltaTarget {
    pub name: String,
    pub position_scale: f32,
    pub normal_scale: f32,
    pub deltas: Vec<PackedMorphVertexDelta>,
}

impl PackedMorphDeltaTarget {
    /// Compresses dense per-vertex position & normal deltas into a sparse `i16`-quantized target,
    /// discarding vertices whose delta magnitudes are at or below `epsilon`.
    pub fn compress_from_dense(
        name: impl Into<String>,
        pos_deltas: &[Vec3],
        normal_deltas: &[Vec3],
        epsilon: f32,
    ) -> Self {
        let count = pos_deltas.len().min(normal_deltas.len());
        let eps_sq = epsilon.max(0.0) * epsilon.max(0.0);

        let mut max_pos = 0.0_f32;
        let mut max_norm = 0.0_f32;
        let mut active_indices = Vec::new();

        for i in 0..count {
            let p = pos_deltas[i];
            let n = normal_deltas[i];
            if p.length_squared() > eps_sq || n.length_squared() > eps_sq {
                active_indices.push(i);
                max_pos = max_pos.max(p.x.abs()).max(p.y.abs()).max(p.z.abs());
                max_norm = max_norm.max(n.x.abs()).max(n.y.abs()).max(n.z.abs());
            }
        }

        let pos_inv = if max_pos > 1e-8 {
            32767.0 / max_pos
        } else {
            0.0
        };
        let norm_inv = if max_norm > 1e-8 {
            32767.0 / max_norm
        } else {
            0.0
        };

        let deltas = active_indices
            .into_iter()
            .map(|idx| {
                let p = pos_deltas[idx];
                let n = normal_deltas[idx];
                PackedMorphVertexDelta {
                    vertex_index: idx as u32,
                    pos_delta_q: [
                        quantize_i16(p.x, pos_inv),
                        quantize_i16(p.y, pos_inv),
                        quantize_i16(p.z, pos_inv),
                    ],
                    normal_delta_q: [
                        quantize_i16(n.x, norm_inv),
                        quantize_i16(n.y, norm_inv),
                        quantize_i16(n.z, norm_inv),
                    ],
                }
            })
            .collect();

        Self {
            name: name.into(),
            position_scale: max_pos,
            normal_scale: max_norm,
            deltas,
        }
    }

    /// Decompresses entry `delta_idx` into `(vertex_index, pos_delta, normal_delta)`.
    pub fn decompress_entry(&self, delta_idx: usize) -> Option<(u32, Vec3, Vec3)> {
        let d = self.deltas.get(delta_idx)?;
        let ps = self.position_scale / 32767.0;
        let ns = self.normal_scale / 32767.0;
        let pos = Vec3::new(
            f32::from(d.pos_delta_q[0]) * ps,
            f32::from(d.pos_delta_q[1]) * ps,
            f32::from(d.pos_delta_q[2]) * ps,
        );
        let norm = Vec3::new(
            f32::from(d.normal_delta_q[0]) * ns,
            f32::from(d.normal_delta_q[1]) * ns,
            f32::from(d.normal_delta_q[2]) * ns,
        );
        Some((d.vertex_index, pos, norm))
    }

    /// Applies this morph target additively at `weight` onto mutable `positions` and `normals` slices.
    pub fn apply_additive(&self, weight: f32, positions: &mut [Vec3], normals: &mut [Vec3]) {
        if weight.abs() <= 1e-6 {
            return;
        }
        let ps = (self.position_scale / 32767.0) * weight;
        let ns = (self.normal_scale / 32767.0) * weight;
        for d in &self.deltas {
            let v_idx = d.vertex_index as usize;
            if let Some(p) = positions.get_mut(v_idx) {
                *p += Vec3::new(
                    f32::from(d.pos_delta_q[0]) * ps,
                    f32::from(d.pos_delta_q[1]) * ps,
                    f32::from(d.pos_delta_q[2]) * ps,
                );
            }
            if let Some(n) = normals.get_mut(v_idx) {
                *n += Vec3::new(
                    f32::from(d.normal_delta_q[0]) * ns,
                    f32::from(d.normal_delta_q[1]) * ns,
                    f32::from(d.normal_delta_q[2]) * ns,
                );
            }
        }
    }

    /// Applies multiple morph targets in batch and re-normalizes normals once at the end.
    pub fn apply_batch(
        targets: &[&Self],
        weights: &[f32],
        positions: &mut [Vec3],
        normals: &mut [Vec3],
    ) {
        for (target, &w) in targets.iter().zip(weights.iter()) {
            target.apply_additive(w, positions, normals);
        }
        for n in normals.iter_mut() {
            if n.length_squared() > 1e-10 {
                *n = n.normalize();
            }
        }
    }

    /// Memory size in bytes of the sparse quantized delta buffer.
    pub fn byte_size(&self) -> usize {
        self.deltas.len() * std::mem::size_of::<PackedMorphVertexDelta>()
    }
}

fn quantize_i16(val: f32, inv_scale: f32) -> i16 {
    (val * inv_scale).round().clamp(-32767.0, 32767.0) as i16
}

/// Interpolation kernel used by [`FfdLatticeCage3D`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LatticeInterpolation {
    /// Piecewise trilinear cell interpolation across grid subdivisions.
    #[default]
    Trilinear,
    /// Global smooth tensor-product Bernstein Bézier volume deformation.
    Bernstein,
}

/// 3D Free-Form Deformation (FFD) lattice cage for stylized squash-and-stretch or armor fitting.
///
/// Mirrors UE 5.9 `DG_Function_LatticeDeform` (`DeformerGraph`, `#029`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FfdLatticeCage3D {
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    pub dims: [usize; 3],
    pub interpolation: LatticeInterpolation,
    pub clamp_uv: bool,
    control_points: Vec<Vec3>,
}

impl FfdLatticeCage3D {
    /// Creates an unperturbed identity lattice cage covering `[bounds_min, bounds_max]` with `dims >= [2, 2, 2]`.
    pub fn identity(
        bounds_min: Vec3,
        bounds_max: Vec3,
        dims: [usize; 3],
        interpolation: LatticeInterpolation,
    ) -> Self {
        let dims = [dims[0].max(2), dims[1].max(2), dims[2].max(2)];
        let total = dims[0] * dims[1] * dims[2];
        let mut control_points = Vec::with_capacity(total);
        let span = bounds_max - bounds_min;

        for k in 0..dims[2] {
            let w = k as f32 / (dims[2] - 1) as f32;
            for j in 0..dims[1] {
                let v = j as f32 / (dims[1] - 1) as f32;
                for i in 0..dims[0] {
                    let u = i as f32 / (dims[0] - 1) as f32;
                    control_points.push(bounds_min + Vec3::new(u * span.x, v * span.y, w * span.z));
                }
            }
        }

        Self {
            bounds_min,
            bounds_max,
            dims,
            interpolation,
            clamp_uv: true,
            control_points,
        }
    }

    fn flat_index(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.dims[1] + j) * self.dims[0] + i
    }

    /// Returns the world position of lattice control point `(i, j, k)`.
    pub fn get_control_point(&self, i: usize, j: usize, k: usize) -> Option<Vec3> {
        if i < self.dims[0] && j < self.dims[1] && k < self.dims[2] {
            Some(self.control_points[self.flat_index(i, j, k)])
        } else {
            None
        }
    }

    /// Sets the world position of lattice control point `(i, j, k)`.
    pub fn set_control_point(&mut self, i: usize, j: usize, k: usize, pos: Vec3) {
        if i < self.dims[0] && j < self.dims[1] && k < self.dims[2] {
            let idx = self.flat_index(i, j, k);
            self.control_points[idx] = pos;
        }
    }

    /// Offsets lattice control point `(i, j, k)` by `delta`.
    pub fn offset_control_point(&mut self, i: usize, j: usize, k: usize, delta: Vec3) {
        if i < self.dims[0] && j < self.dims[1] && k < self.dims[2] {
            let idx = self.flat_index(i, j, k);
            self.control_points[idx] += delta;
        }
    }

    /// Evaluates the deformed 3D position of input point `p`.
    pub fn deform_point(&self, p: Vec3) -> Vec3 {
        let span = self.bounds_max - self.bounds_min;
        let mut uvw = Vec3::new(
            if span.x.abs() > 1e-6 {
                (p.x - self.bounds_min.x) / span.x
            } else {
                0.0
            },
            if span.y.abs() > 1e-6 {
                (p.y - self.bounds_min.y) / span.y
            } else {
                0.0
            },
            if span.z.abs() > 1e-6 {
                (p.z - self.bounds_min.z) / span.z
            } else {
                0.0
            },
        );
        if self.clamp_uv {
            uvw = uvw.clamp(Vec3::ZERO, Vec3::ONE);
        }

        match self.interpolation {
            LatticeInterpolation::Trilinear => self.eval_trilinear(uvw),
            LatticeInterpolation::Bernstein => self.eval_bernstein(uvw),
        }
    }

    /// Deforms a `(position, normal)` pair using finite-difference Jacobian inverse-transpose for normals.
    pub fn deform_point_and_normal(&self, p: Vec3, n: Vec3) -> (Vec3, Vec3) {
        let out_p = self.deform_point(p);
        let span = (self.bounds_max - self.bounds_min).abs();
        let eps = (span.min_element() * 1e-3).max(1e-4);
        let dx = (self.deform_point(p + Vec3::X * eps) - self.deform_point(p - Vec3::X * eps))
            / (2.0 * eps);
        let dy = (self.deform_point(p + Vec3::Y * eps) - self.deform_point(p - Vec3::Y * eps))
            / (2.0 * eps);
        let dz = (self.deform_point(p + Vec3::Z * eps) - self.deform_point(p - Vec3::Z * eps))
            / (2.0 * eps);
        let jac = Mat3::from_cols(dx, dy, dz);
        let det = jac.determinant();
        let out_n = if det.abs() > 1e-8 {
            (jac.inverse().transpose() * n).normalize_or(n)
        } else {
            n.normalize_or_zero()
        };
        (out_p, out_n)
    }

    fn eval_trilinear(&self, uvw: Vec3) -> Vec3 {
        let [nx, ny, nz] = self.dims;
        let sx = uvw.x * (nx - 1) as f32;
        let sy = uvw.y * (ny - 1) as f32;
        let sz = uvw.z * (nz - 1) as f32;

        let i0 = (sx.floor() as isize).clamp(0, (nx - 2) as isize) as usize;
        let j0 = (sy.floor() as isize).clamp(0, (ny - 2) as isize) as usize;
        let k0 = (sz.floor() as isize).clamp(0, (nz - 2) as isize) as usize;
        let fx = sx - i0 as f32;
        let fy = sy - j0 as f32;
        let fz = sz - k0 as f32;

        let c = |di: usize, dj: usize, dk: usize| {
            self.control_points[self.flat_index(i0 + di, j0 + dj, k0 + dk)]
        };

        let c00 = c(0, 0, 0).lerp(c(1, 0, 0), fx);
        let c10 = c(0, 1, 0).lerp(c(1, 1, 0), fx);
        let c01 = c(0, 0, 1).lerp(c(1, 0, 1), fx);
        let c11 = c(0, 1, 1).lerp(c(1, 1, 1), fx);

        let c0 = c00.lerp(c10, fy);
        let c1 = c01.lerp(c11, fy);
        c0.lerp(c1, fz)
    }

    fn eval_bernstein(&self, uvw: Vec3) -> Vec3 {
        let [nx, ny, nz] = self.dims;
        let bx = bernstein_basis(nx - 1, uvw.x);
        let by = bernstein_basis(ny - 1, uvw.y);
        let bz = bernstein_basis(nz - 1, uvw.z);

        let mut acc = Vec3::ZERO;
        for (k, &wk) in bz.iter().enumerate() {
            for (j, &wj) in by.iter().enumerate() {
                let wjk = wj * wk;
                for (i, &wi) in bx.iter().enumerate() {
                    acc += self.control_points[self.flat_index(i, j, k)] * (wi * wjk);
                }
            }
        }
        acc
    }
}

fn bernstein_basis(degree: usize, t: f32) -> Vec<f32> {
    let mut b = vec![0.0_f32; degree + 1];
    b[0] = 1.0;
    let one_minus_t = 1.0 - t;
    for j in 1..=degree {
        let mut saved = 0.0_f32;
        for bk in b.iter_mut().take(j) {
            let temp = *bk;
            *bk = saved + one_minus_t * temp;
            saved = t * temp;
        }
        b[j] = saved;
    }
    b
}

/// Self-contained WGSL compute kernel executing Dual-Quaternion Skinning (`@workgroup_size(64)`)
/// with antipodal hemisphere alignment, DLB normalization, and optional per-vertex morph deltas.
///
/// Mirrors UE 5.9 `DeformerGraph` (`OptimusKernelSource`, `#029`, `#030`).
pub const DEFORMER_DQS_WGSL: &str = r#"
struct DualQuat {
    real: vec4<f32>,
    dual: vec4<f32>,
};

struct SkinVertexIn {
    position: vec3<f32>,
    _pad0: u32,
    normal: vec3<f32>,
    _pad1: u32,
    joints: vec4<u32>,
    weights: vec4<f32>,
};

struct DeformedVertexOut {
    position: vec3<f32>,
    _pad0: f32,
    normal: vec3<f32>,
    _pad1: f32,
};

struct DeformParams {
    vertex_count: u32,
    bone_count: u32,
    apply_morphs: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: DeformParams;
@group(0) @binding(1) var<storage, read> bone_dqs: array<DualQuat>;
@group(0) @binding(2) var<storage, read> vertices_in: array<SkinVertexIn>;
@group(0) @binding(3) var<storage, read> morph_deltas_pos: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> morph_deltas_norm: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> vertices_out: array<DeformedVertexOut>;

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

fn quat_conj(q: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(-q.x, -q.y, -q.z, q.w);
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn dq_blend_4(joints: vec4<u32>, weights: vec4<f32>) -> DualQuat {
    var sum_r = vec4<f32>(0.0);
    var sum_d = vec4<f32>(0.0);
    var has_ref = false;
    var ref_r = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var total_w = 0.0;

    for (var i = 0u; i < 4u; i = i + 1u) {
        let w = weights[i];
        let j = joints[i];
        if (w > 1e-7 && j < params.bone_count) {
            let dq = bone_dqs[j];
            if (!has_ref) {
                ref_r = dq.real;
                has_ref = true;
            }
            let sign = select(1.0, -1.0, dot(ref_r, dq.real) < 0.0);
            let sw = w * sign;
            sum_r = sum_r + dq.real * sw;
            sum_d = sum_d + dq.dual * sw;
            total_w = total_w + w;
        }
    }

    if (total_w <= 1e-7) {
        return DualQuat(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(0.0));
    }

    let inv_len = inverseSqrt(max(dot(sum_r, sum_r), 1e-12));
    let qr = sum_r * inv_len;
    let qd_raw = sum_d * inv_len;
    let qd = qd_raw - qr * dot(qr, qd_raw);
    return DualQuat(qr, qd);
}

@compute @workgroup_size(64)
fn cs_deform_dqs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.vertex_count) {
        return;
    }

    let vin = vertices_in[idx];
    var p = vin.position;
    var n = vin.normal;

    if (params.apply_morphs != 0u) {
        p = p + morph_deltas_pos[idx].xyz;
        n = normalize(n + morph_deltas_norm[idx].xyz);
    }

    let dq = dq_blend_4(vin.joints, vin.weights);
    let trans = 2.0 * quat_mul(dq.dual, quat_conj(dq.real)).xyz;
    let out_pos = quat_rotate(dq.real, p) + trans;
    let out_norm = normalize(quat_rotate(dq.real, n));

    vertices_out[idx] = DeformedVertexOut(out_pos, 0.0, out_norm, 0.0);
}
"#;

// ============================================================================
// Unit Tests (>= 15 Verification Suites)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim_tree::Bone3D;
    use std::f32::consts::{FRAC_PI_2, PI};

    fn build_humanoid_pbik() -> FullBodyPbikSolver {
        let mut solver = FullBodyPbikSolver::new();
        // 0: Pelvis (root)
        let pelvis = solver.add_bone("Pelvis", None, Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY);
        // Left leg: 1..=3
        let l_thigh = solver.add_bone(
            "LeftThigh",
            Some(pelvis),
            Vec3::new(-0.12, 0.92, 0.0),
            Quat::IDENTITY,
        );
        let l_shin = solver.add_bone(
            "LeftShin",
            Some(l_thigh),
            Vec3::new(-0.12, 0.48, 0.0),
            Quat::IDENTITY,
        );
        let _l_foot = solver.add_bone(
            "LeftFoot",
            Some(l_shin),
            Vec3::new(-0.12, 0.05, 0.0),
            Quat::IDENTITY,
        );
        // Right leg: 4..=6
        let r_thigh = solver.add_bone(
            "RightThigh",
            Some(pelvis),
            Vec3::new(0.12, 0.92, 0.0),
            Quat::IDENTITY,
        );
        let r_shin = solver.add_bone(
            "RightShin",
            Some(r_thigh),
            Vec3::new(0.12, 0.48, 0.0),
            Quat::IDENTITY,
        );
        let _r_foot = solver.add_bone(
            "RightFoot",
            Some(r_shin),
            Vec3::new(0.12, 0.05, 0.0),
            Quat::IDENTITY,
        );
        // Spine -> Chest -> Right Arm: 7..=12
        let spine = solver.add_bone(
            "Spine",
            Some(pelvis),
            Vec3::new(0.0, 1.15, 0.0),
            Quat::IDENTITY,
        );
        let chest = solver.add_bone(
            "Chest",
            Some(spine),
            Vec3::new(0.0, 1.40, 0.0),
            Quat::IDENTITY,
        );
        let r_clav = solver.add_bone(
            "RightClavicle",
            Some(chest),
            Vec3::new(0.08, 1.45, 0.0),
            Quat::IDENTITY,
        );
        let r_upper = solver.add_bone(
            "RightUpperArm",
            Some(r_clav),
            Vec3::new(0.20, 1.45, 0.0),
            Quat::IDENTITY,
        );
        let r_fore = solver.add_bone(
            "RightForearm",
            Some(r_upper),
            Vec3::new(0.48, 1.45, 0.0),
            Quat::IDENTITY,
        );
        let _r_hand = solver.add_bone(
            "RightHand",
            Some(r_fore),
            Vec3::new(0.73, 1.45, 0.0),
            Quat::IDENTITY,
        );

        // Stiff torso, flexible limbs, knee hinges + preferred angles
        solver.set_joint_setting(
            pelvis,
            PbikJointSetting {
                rotation_stiffness: 0.80,
                ..Default::default()
            },
        );
        solver.set_joint_setting(
            chest,
            PbikJointSetting {
                rotation_stiffness: 0.70,
                ..Default::default()
            },
        );
        let knee_setting = PbikJointSetting {
            limit: PbikJointLimit::Hinge {
                axis: Vec3::X,
                min_rad: 0.0,
                max_rad: 2.3,
            },
            preferred_angles: Vec3::new(0.25, 0.0, 0.0),
            use_preferred_angles: true,
            ..Default::default()
        };
        solver.set_joint_setting(l_shin, knee_setting);
        solver.set_joint_setting(r_shin, knee_setting);

        solver
    }

    fn assert_exact_bone_lengths(solver: &FullBodyPbikSolver, out: &[PbikBoneOutput], tol: f32) {
        for i in 0..solver.bone_count() {
            if let Some(p) = solver.bones[i].parent {
                let expected = solver.segment_length(i);
                let actual = out[i].world_position.distance(out[p].world_position);
                assert!(
                    (actual - expected).abs() < tol,
                    "bone {} length drifted: expected {}, got {}",
                    solver.bones[i].name,
                    expected,
                    actual
                );
            }
        }
    }

    #[test]
    fn pbik_distant_reach_pulls_spine_and_clavicle_with_pinned_feet() {
        let solver = build_humanoid_pbik();
        let l_foot = solver.find_bone("LeftFoot").unwrap();
        let r_foot = solver.find_bone("RightFoot").unwrap();
        let r_hand = solver.find_bone("RightHand").unwrap();
        let chest = solver.find_bone("Chest").unwrap();
        let r_clav = solver.find_bone("RightClavicle").unwrap();

        // Target is far beyond single-arm reach (initial chest->hand ~0.73m; target is ~1.18m right/up/forward).
        let target_hand = Vec3::new(1.12, 1.56, 0.32);
        let effectors = [
            PbikEffector::at_position(l_foot, Vec3::new(-0.12, 0.05, 0.0)),
            PbikEffector::at_position(r_foot, Vec3::new(0.12, 0.05, 0.0)),
            PbikEffector::at_position(r_hand, target_hand),
        ];

        let out = solver.solve(&effectors, &PbikSolverSettings::default());
        assert_exact_bone_lengths(&solver, &out, 1e-3);

        // Feet must stay pinned near their targets.
        let l_err = out[l_foot]
            .world_position
            .distance(Vec3::new(-0.12, 0.05, 0.0));
        let r_err = out[r_foot]
            .world_position
            .distance(Vec3::new(0.12, 0.05, 0.0));
        assert!(
            l_err < 0.06,
            "l_err={}\n{}",
            l_err,
            out.iter()
                .enumerate()
                .map(|(i, b)| format!(
                    "{}: pos={:?} lrot={:?}",
                    solver.bones[i].name, b.world_position, b.local_rotation
                ))
                .collect::<Vec<_>>()
                .join("\n")
        );
        assert!(
            r_err < 0.06,
            "r_foot drifted {} -> {:?}",
            r_err,
            out[r_foot].world_position
        );

        // Chest and clavicle must lean/shift significantly toward +X/+Z compared to rest pose.
        assert!(
            out[chest].world_position.x > 0.10,
            "chest should lean toward reach: {:?}",
            out[chest].world_position
        );
        assert!(
            out[r_clav].world_position.x > 0.20,
            "clavicle should lean toward reach: {:?}",
            out[r_clav].world_position
        );

        // Hand reaches close to distant target (much closer than initial 0.73 -> 1.12).
        let hand_err = out[r_hand].world_position.distance(target_hand);
        assert!(hand_err < 0.10, "hand err too high: {}", hand_err);
    }

    #[test]
    fn pbik_hinge_knee_limit_strictly_clamped() {
        let mut solver = FullBodyPbikSolver::new();
        let hip = solver.add_bone("Hip", None, Vec3::new(0.0, 1.0, 0.0), Quat::IDENTITY);
        let thigh = solver.add_bone("Thigh", Some(hip), Vec3::new(0.0, 0.9, 0.0), Quat::IDENTITY);
        let shin = solver.add_bone(
            "Shin",
            Some(thigh),
            Vec3::new(0.0, 0.5, 0.0),
            Quat::IDENTITY,
        );
        let foot = solver.add_bone("Foot", Some(shin), Vec3::new(0.0, 0.1, 0.0), Quat::IDENTITY);

        // Hinge around X restricted strictly to [0.0, 1.6] radians (zero side sway, zero hyperextension).
        solver.set_joint_setting(
            shin,
            PbikJointSetting {
                limit: PbikJointLimit::Hinge {
                    axis: Vec3::X,
                    min_rad: 0.0,
                    max_rad: 1.6,
                },
                preferred_angles: Vec3::new(0.35, 0.0, 0.0),
                use_preferred_angles: true,
                ..Default::default()
            },
        );

        let effectors = [PbikEffector::at_position(foot, Vec3::new(0.15, 0.35, 0.25))];
        let settings = PbikSolverSettings {
            root_behavior: PbikRootBehavior::PinRootPositionOnly,
            ..Default::default()
        };
        let out = solver.solve(&effectors, &settings);
        assert_exact_bone_lengths(&solver, &out, 1e-3);

        // Verify local rotation on `shin` lies strictly along +X and within [0, 1.6].
        let (swing, twist) = swing_twist_decompose(out[shin].local_rotation, Vec3::X);
        let swing_angle = 2.0 * Vec3::new(swing.x, swing.y, swing.z).length().atan2(swing.w);
        assert!(
            swing_angle < 1e-3,
            "off-axis hinge swing leaked: {}",
            swing_angle
        );

        let twist_angle = 2.0
            * Vec3::new(twist.x, twist.y, twist.z)
                .dot(Vec3::X)
                .atan2(twist.w);
        assert!(
            (-1e-3..=1.6 + 1e-3).contains(&twist_angle),
            "knee hinge exceeded [0, 1.6]: {}",
            twist_angle
        );
    }

    #[test]
    fn pbik_cone_limit_clamps_shoulder_swing_and_twist() {
        let mut solver = FullBodyPbikSolver::new();
        let chest = solver.add_bone("Chest", None, Vec3::ZERO, Quat::IDENTITY);
        let arm = solver.add_bone(
            "UpperArm",
            Some(chest),
            Vec3::new(0.2, 0.0, 0.0),
            Quat::IDENTITY,
        );
        let fore = solver.add_bone(
            "Forearm",
            Some(arm),
            Vec3::new(0.5, 0.0, 0.0),
            Quat::IDENTITY,
        );
        let hand = solver.add_bone("Hand", Some(fore), Vec3::new(0.8, 0.0, 0.0), Quat::IDENTITY);

        let swing_cap = 0.55_f32;
        let twist_cap = 0.35_f32;
        solver.set_joint_setting(
            arm,
            PbikJointSetting {
                limit: PbikJointLimit::Cone {
                    swing_limit_rad: swing_cap,
                    twist_limit_rad: twist_cap,
                },
                twist_axis: Some(Vec3::X),
                ..Default::default()
            },
        );

        // Pull hand behind and upward beyond cone cap with twisted target rotation.
        let eff = PbikEffector::with_transform(
            hand,
            Vec3::new(-0.3, 0.6, 0.2),
            Quat::from_rotation_x(1.4),
        );
        let settings = PbikSolverSettings {
            root_behavior: PbikRootBehavior::PinToInput,
            ..Default::default()
        };
        let out = solver.solve(&[eff], &settings);
        assert_exact_bone_lengths(&solver, &out, 1e-3);

        let (swing, twist) = swing_twist_decompose(out[arm].local_rotation, Vec3::X);
        let swing_ang = 2.0 * Vec3::new(swing.x, swing.y, swing.z).length().atan2(swing.w);
        let twist_ang = 2.0
            * Vec3::new(twist.x, twist.y, twist.z)
                .dot(Vec3::X)
                .atan2(twist.w)
                .abs();
        assert!(
            swing_ang <= swing_cap + 1e-3,
            "swing {} > {}",
            swing_ang,
            swing_cap
        );
        assert!(
            twist_ang <= twist_cap + 1e-3,
            "twist {} > {}",
            twist_ang,
            twist_cap
        );
    }

    #[test]
    fn pbik_locked_joint_preserves_reference_local_rotation() {
        let mut solver = FullBodyPbikSolver::new();
        let root = solver.add_bone("Root", None, Vec3::ZERO, Quat::IDENTITY);
        let b1 = solver.add_bone(
            "LockedSpine",
            Some(root),
            Vec3::new(0.0, 0.5, 0.0),
            Quat::IDENTITY,
        );
        let b2 = solver.add_bone(
            "FreeNeck",
            Some(b1),
            Vec3::new(0.0, 1.0, 0.0),
            Quat::IDENTITY,
        );
        let tip = solver.add_bone("Head", Some(b2), Vec3::new(0.0, 1.4, 0.0), Quat::IDENTITY);

        solver.set_joint_setting(
            b1,
            PbikJointSetting {
                limit: PbikJointLimit::Locked,
                ..Default::default()
            },
        );
        let eff = PbikEffector::at_position(tip, Vec3::new(0.4, 1.25, 0.0));
        let settings = PbikSolverSettings {
            root_behavior: PbikRootBehavior::PinToInput,
            ..Default::default()
        };
        let out = solver.solve(&[eff], &settings);
        assert_exact_bone_lengths(&solver, &out, 1e-3);
        assert!(out[b1].local_rotation.angle_between(Quat::IDENTITY) < 1e-3);
    }

    #[test]
    fn pbik_rotation_stiffness_concentrates_bend_in_flexible_bones() {
        let mut solver = FullBodyPbikSolver::new();
        let b0 = solver.add_bone("StiffBase", None, Vec3::ZERO, Quat::IDENTITY);
        let b1 = solver.add_bone(
            "StiffMid",
            Some(b0),
            Vec3::new(0.0, 0.5, 0.0),
            Quat::IDENTITY,
        );
        let b2 = solver.add_bone(
            "FlexArm",
            Some(b1),
            Vec3::new(0.0, 1.0, 0.0),
            Quat::IDENTITY,
        );
        let b3 = solver.add_bone("Tip", Some(b2), Vec3::new(0.0, 1.5, 0.0), Quat::IDENTITY);

        solver.set_joint_setting(
            b1,
            PbikJointSetting {
                rotation_stiffness: 0.92,
                ..Default::default()
            },
        );

        let eff = PbikEffector::at_position(b3, Vec3::new(0.35, 1.35, 0.0));
        let settings = PbikSolverSettings {
            root_behavior: PbikRootBehavior::PinToInput,
            ..Default::default()
        };
        let out = solver.solve(&[eff], &settings);

        let bend_stiff = out[b1].local_rotation.angle_between(Quat::IDENTITY);
        let bend_flex = out[b2].local_rotation.angle_between(Quat::IDENTITY);
        assert!(
            bend_flex > bend_stiff * 2.0,
            "expected flexible joint ({}) to bend much more than stiff joint ({})",
            bend_flex,
            bend_stiff
        );
    }

    #[test]
    fn pbik_from_skeleton_3d_roundtrip_extracts_valid_local_rotations() {
        let mut skel = Skeleton3D::new();
        let b0 = skel.add_bone(Bone3D::new("Root", None));
        let b1 = skel.add_bone(
            Bone3D::new("Mid", Some(b0))
                .with_rest(Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0))),
        );
        let b2 = skel.add_bone(
            Bone3D::new("Tip", Some(b1))
                .with_rest(Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0))),
        );

        let solver = FullBodyPbikSolver::from_skeleton_3d(&mut skel);
        let eff = PbikEffector::at_position(b2, Vec3::new(1.0, 1.5, 0.0));
        let out = solver.solve(
            &[eff],
            &PbikSolverSettings {
                root_behavior: PbikRootBehavior::PinRootPositionOnly,
                ..Default::default()
            },
        );
        assert_exact_bone_lengths(&solver, &out, 1e-3);
        let reconstructed_tip_rot =
            (out[b0].local_rotation * out[b1].local_rotation * out[b2].local_rotation).normalize();
        assert!(reconstructed_tip_rot.angle_between(out[b2].world_rotation) < 1e-4);
    }

    #[test]
    fn spline_arc_length_table_strictly_monotonic_and_accurate() {
        let spline = CatmullRomControlSpline::from_points(vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 2.0, 0.5),
            Vec3::new(3.0, 1.0, -1.0),
            Vec3::new(5.0, 3.5, 0.0),
        ]);
        let table = spline.arc_lengths();
        assert!(table.len() > 20);
        for w in table.windows(2) {
            assert!(w[1] >= w[0], "arc length decreased: {} -> {}", w[0], w[1]);
        }
        assert!(spline.total_length() > 5.0);

        let mid = spline.sample_at_distance(spline.total_length() * 0.5);
        assert!((mid.arc_length - spline.total_length() * 0.5).abs() < 1e-4);
        assert!((mid.tangent.length() - 1.0).abs() < 1e-4);
        assert!(mid.tangent.dot(mid.normal).abs() < 1e-4);
    }

    #[test]
    fn spline_rmf_vertical_s_curve_has_zero_gimbal_flips() {
        // Passes vertically along +Y, bends horizontally, and descends -Y:
        // classic Frenet-Serret / fixed-Y up vectors flip 180 degrees here; RMF must remain smooth.
        let spline = CatmullRomControlSpline::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(1.2, 2.5, 0.0),
                Vec3::new(2.0, 1.5, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
            ],
            false,
            32,
            Vec3::Z,
        );

        let samples = spline.samples();
        for w in samples.windows(2) {
            let dot_n = w[0].normal.dot(w[1].normal);
            assert!(
                dot_n > 0.90,
                "RMF normal flipped along vertical S-curve: dot={} ({:?} -> {:?})",
                dot_n,
                w[0].normal,
                w[1].normal
            );
        }
    }

    #[test]
    fn spline_ik_chain_preserves_exact_bone_lengths_and_distributes_roll() {
        let spline = CatmullRomControlSpline::from_points(vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.2, 0.6),
            Vec3::new(0.4, 2.4, 0.0),
            Vec3::new(0.8, 3.2, -0.5),
        ]);
        let lengths = [0.6, 0.5, 0.45, 0.4];
        let settings = SplineIkSettings {
            alignment: SplineFitAlignment::PreserveLengths,
            start_roll_rad: 0.0,
            end_roll_rad: FRAC_PI_2,
            ..Default::default()
        };

        let sol = SplineIkChainSolver::solve_chain(&spline, &lengths, &settings);
        assert_eq!(sol.bones.len(), lengths.len());

        // Check exact chord lengths between joints and tip.
        for (i, &expected_len) in lengths.iter().enumerate() {
            let p_next = if i + 1 < sol.bones.len() {
                sol.bones[i + 1].position
            } else {
                sol.tip_position
            };
            let actual = sol.bones[i].position.distance(p_next);
            assert!(
                (actual - expected_len).abs() < 1e-4,
                "segment {} length {} != {}",
                i,
                actual,
                expected_len
            );
        }

        // Check monotonic roll interpolation from 0 to PI/2.
        assert!(sol.bones[0].roll_rad.abs() < 1e-5);
        assert!(sol.bones[3].roll_rad > sol.bones[1].roll_rad);
    }

    #[test]
    fn spline_ik_stretch_to_curve_spans_full_arc_length() {
        let spline = CatmullRomControlSpline::from_points(vec![
            Vec3::ZERO,
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.0, 4.0, 0.0),
            Vec3::new(0.0, 6.0, 0.0),
        ]);
        let lengths = [1.0, 1.0, 1.0];
        let settings = SplineIkSettings {
            alignment: SplineFitAlignment::StretchToCurve,
            ..Default::default()
        };
        let sol = SplineIkChainSolver::solve_chain(&spline, &lengths, &settings);
        assert!((sol.applied_scale - 2.0).abs() < 1e-3);
        assert!(sol.tip_position.distance(Vec3::new(0.0, 6.0, 0.0)) < 1e-3);
    }

    #[test]
    fn spring_chain_trails_character_acceleration_and_respects_cone_and_length() {
        let configs = vec![
            SpringBoneConfig {
                length: 0.25,
                rest_local_dir: Vec3::NEG_Y,
                frequency_hz: 3.0,
                damping_ratio: 0.6,
                cone_limit_rad: 0.7,
                gravity_scale: 0.0,
            },
            SpringBoneConfig {
                length: 0.25,
                rest_local_dir: Vec3::NEG_Y,
                frequency_hz: 3.0,
                damping_ratio: 0.6,
                cone_limit_rad: 0.7,
                gravity_scale: 0.0,
            },
        ];
        let mut chain = ControlRigSpringChain::new(configs.clone(), Vec3::ZERO, Quat::IDENTITY);

        // Accelerate character abruptly along +X.
        let mut root_x = 0.0_f32;
        for step_idx in 1..=6 {
            root_x += 0.05 * step_idx as f32;
            chain.step(
                Vec3::new(root_x, 0.0, 0.0),
                Quat::IDENTITY,
                1.0 / 60.0,
                Vec3::ZERO,
                Vec3::ZERO,
            );
        }

        // Secondary ponytail must lag behind `root_x` in X!
        assert!(
            chain.states()[0].world_position.x < root_x - 0.01,
            "ponytail did not trail root X={} (got {})",
            root_x,
            chain.states()[0].world_position.x
        );

        // Exact segment lengths must be preserved.
        let p0 = Vec3::new(root_x, 0.0, 0.0);
        let p1 = chain.states()[0].world_position;
        let p2 = chain.states()[1].world_position;
        assert!((p1.distance(p0) - 0.25).abs() < 1e-4);
        assert!((p2.distance(p1) - 0.25).abs() < 1e-4);

        // Cone limit strictly respected.
        let dir0 = (p1 - p0).normalize();
        assert!(dir0.angle_between(Vec3::NEG_Y) <= 0.7 + 1e-3);

        // Settle when root stops moving.
        for _ in 0..180 {
            chain.step(p0, Quat::IDENTITY, 1.0 / 60.0, Vec3::ZERO, Vec3::ZERO);
        }
        assert!(
            chain.states()[0]
                .world_position
                .distance(p0 + Vec3::new(0.0, -0.25, 0.0))
                < 1e-3
        );
    }

    #[test]
    fn dqs_180_degree_twist_preserves_cylinder_radius_while_lbs_collapses() {
        let radius = 0.5_f32;
        let segments = 16;
        let mut verts = Vec::with_capacity(segments);
        for i in 0..segments {
            let theta = (i as f32 / segments as f32) * std::f32::consts::TAU;
            let n = Vec3::new(0.0, theta.cos(), theta.sin());
            verts.push(SkinVertexInput {
                position: Vec3::new(1.0, radius * theta.cos(), radius * theta.sin()),
                normal: n,
                bone_indices: [0, 1, 0, 0],
                bone_weights: [0.5, 0.5, 0.0, 0.0],
            });
        }

        let twist_rot = Quat::from_rotation_x(PI);
        let bone_dqs = [
            DualQuatSkin::IDENTITY,
            DualQuatSkin::from_rotation_translation(twist_rot, Vec3::ZERO),
        ];
        let bone_mats = [Mat4::IDENTITY, Mat4::from_quat(twist_rot)];

        let dqs_out = evaluate_dqs_vertex_batch(&verts, &bone_dqs);
        let lbs_out = evaluate_lbs_vertex_batch(&verts, &bone_mats);

        for (dqs_v, lbs_v) in dqs_out.iter().zip(lbs_out.iter()) {
            let r_dqs = Vec3::new(0.0, dqs_v.position.y, dqs_v.position.z).length();
            let r_lbs = Vec3::new(0.0, lbs_v.position.y, lbs_v.position.z).length();
            assert!(
                r_dqs > 0.99 * radius,
                "DQS lost volume: radius {} vs {}",
                r_dqs,
                radius
            );
            assert!(r_lbs < 1e-4, "expected LBS 180-deg collapse, got {}", r_lbs);
            assert!((dqs_v.normal.length() - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn dqs_antipodal_hemisphere_alignment_invariant_to_negation() {
        let dq0 = DualQuatSkin::from_rotation_translation(Quat::IDENTITY, Vec3::ZERO);
        let dq1_pos = DualQuatSkin::from_rotation_translation(
            Quat::from_rotation_y(2.4),
            Vec3::new(0.5, 0.2, -0.3),
        );
        let dq1_neg = dq1_pos.negated();

        let p = Vec3::new(0.3, 0.8, -0.2);
        let n = Vec3::new(0.0, 1.0, 0.0);
        let v = SkinVertexInput {
            position: p,
            normal: n,
            bone_indices: [0, 1, 0, 0],
            bone_weights: [0.4, 0.6, 0.0, 0.0],
        };

        let out_pos = evaluate_dqs_vertex_batch(&[v], &[dq0, dq1_pos]);
        let out_neg = evaluate_dqs_vertex_batch(&[v], &[dq0, dq1_neg]);

        assert!(out_pos[0].position.distance(out_neg[0].position) < 1e-5);
        assert!(out_pos[0].normal.distance(out_neg[0].normal) < 1e-5);
    }

    #[test]
    fn dqs_transform_point_matches_mat4_rigid_transform() {
        let rot = Quat::from_euler(bevy_math::EulerRot::YXZ, 0.7, -0.4, 1.1);
        let trans = Vec3::new(2.5, -1.25, 4.0);
        let dq = DualQuatSkin::from_rotation_translation(rot, trans);
        let mat = Mat4::from_rotation_translation(rot, trans);

        let p = Vec3::new(-0.8, 1.7, 0.45);
        let n = Vec3::new(0.3, 0.8, -0.5).normalize();
        assert!(dq.transform_point(p).distance(mat.transform_point3(p)) < 1e-5);
        assert!(
            dq.transform_normal(n)
                .distance(mat.transform_vector3(n).normalize())
                < 1e-5
        );
    }

    #[test]
    fn packed_morph_delta_target_sparse_compression_and_decompression() {
        let mut dense_pos = vec![Vec3::ZERO; 100];
        let mut dense_norm = vec![Vec3::ZERO; 100];
        dense_pos[12] = Vec3::new(0.04, -0.02, 0.01);
        dense_norm[12] = Vec3::new(0.1, 0.2, -0.05);
        dense_pos[77] = Vec3::new(-0.08, 0.06, 0.03);
        dense_norm[77] = Vec3::new(-0.2, 0.1, 0.15);

        let packed =
            PackedMorphDeltaTarget::compress_from_dense("Smile", &dense_pos, &dense_norm, 1e-5);
        assert_eq!(packed.deltas.len(), 2);
        assert!(packed.byte_size() < 100 * 24 / 10);

        let (idx0, p0, n0) = packed.decompress_entry(0).unwrap();
        assert_eq!(idx0, 12);
        assert!(p0.distance(dense_pos[12]) < 1e-4);
        assert!(n0.distance(dense_norm[12]) < 1e-4);

        let mut verts = vec![Vec3::ZERO; 100];
        let mut norms = vec![Vec3::Y; 100];
        PackedMorphDeltaTarget::apply_batch(&[&packed], &[0.5], &mut verts, &mut norms);
        assert!(verts[77].distance(dense_pos[77] * 0.5) < 1e-4);
        assert!(verts[0].length() < 1e-6);
        assert!((norms[12].length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn ffd_lattice_identity_cage_invariant_and_deforms_when_perturbed() {
        let min = Vec3::new(-1.0, 0.0, -1.0);
        let max = Vec3::new(1.0, 2.0, 1.0);
        let test_pts = [
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(-0.6, 0.4, 0.7),
            Vec3::new(0.85, 1.75, -0.45),
        ];

        for interp in [
            LatticeInterpolation::Trilinear,
            LatticeInterpolation::Bernstein,
        ] {
            let cage = FfdLatticeCage3D::identity(min, max, [3, 4, 3], interp);
            for &p in &test_pts {
                let dp = cage.deform_point(p);
                assert!(
                    dp.distance(p) < 1e-5,
                    "{:?} identity cage altered {:?} -> {:?}",
                    interp,
                    p,
                    dp
                );
            }
        }

        // Squash top plane downward and confirm interior point drops + normal remains unit length.
        let mut squash_cage =
            FfdLatticeCage3D::identity(min, max, [2, 2, 2], LatticeInterpolation::Trilinear);
        for k in 0..2 {
            for i in 0..2 {
                squash_cage.offset_control_point(i, 1, k, Vec3::new(0.0, -0.5, 0.0));
            }
        }
        let (deformed_p, deformed_n) = squash_cage.deform_point_and_normal(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0).normalize(),
        );
        assert!((deformed_p.y - 0.75).abs() < 1e-4);
        assert!((deformed_n.length() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn deformer_dqs_wgsl_contains_required_compute_kernel_symbols() {
        assert!(DEFORMER_DQS_WGSL.contains("@compute @workgroup_size(64)"));
        assert!(DEFORMER_DQS_WGSL.contains("fn cs_deform_dqs"));
        assert!(DEFORMER_DQS_WGSL.contains("dot(ref_r, dq.real) < 0.0"));
        assert!(DEFORMER_DQS_WGSL.contains("struct DualQuat"));
    }

    #[test]
    fn spring_chain_under_damped_vs_critically_damped_response() {
        let cfg_under = vec![SpringBoneConfig {
            length: 0.4,
            rest_local_dir: Vec3::NEG_Y,
            frequency_hz: 2.5,
            damping_ratio: 0.15,
            cone_limit_rad: 1.4,
            gravity_scale: 0.0,
        }];
        let cfg_crit = vec![SpringBoneConfig {
            length: 0.4,
            rest_local_dir: Vec3::NEG_Y,
            frequency_hz: 2.5,
            damping_ratio: 1.0,
            cone_limit_rad: 1.4,
            gravity_scale: 0.0,
        }];

        let mut under = ControlRigSpringChain::new(cfg_under, Vec3::ZERO, Quat::IDENTITY);
        let mut crit = ControlRigSpringChain::new(cfg_crit, Vec3::ZERO, Quat::IDENTITY);

        // Snap attachment quickly along +X then hold stationary.
        for _ in 0..3 {
            under.step(
                Vec3::new(0.25, 0.0, 0.0),
                Quat::IDENTITY,
                1.0 / 60.0,
                Vec3::ZERO,
                Vec3::ZERO,
            );
            crit.step(
                Vec3::new(0.25, 0.0, 0.0),
                Quat::IDENTITY,
                1.0 / 60.0,
                Vec3::ZERO,
                Vec3::ZERO,
            );
        }

        let mut max_under_overshoot = 0.0_f32;
        let mut max_crit_overshoot = 0.0_f32;
        for _ in 0..45 {
            under.step(
                Vec3::new(0.25, 0.0, 0.0),
                Quat::IDENTITY,
                1.0 / 60.0,
                Vec3::ZERO,
                Vec3::ZERO,
            );
            crit.step(
                Vec3::new(0.25, 0.0, 0.0),
                Quat::IDENTITY,
                1.0 / 60.0,
                Vec3::ZERO,
                Vec3::ZERO,
            );
            max_under_overshoot =
                max_under_overshoot.max(under.states()[0].world_position.x - 0.25);
            max_crit_overshoot = max_crit_overshoot.max(crit.states()[0].world_position.x - 0.25);
        }

        assert!(
            max_under_overshoot > 0.01 && max_under_overshoot > max_crit_overshoot,
            "under-damped overshoot {} should exceed critically-damped {}",
            max_under_overshoot,
            max_crit_overshoot
        );
    }

    #[test]
    fn dqs_from_skeleton_3d_zero_alloc_batch_and_spline_squash_stretch() {
        let mut skel = Skeleton3D::new();
        let b0 = skel.add_bone(Bone3D::new("Root", None));
        let b1 = skel.add_bone(
            Bone3D::new("Forearm", Some(b0))
                .with_rest(Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)))
                .with_inverse_bind(Mat4::from_translation(Vec3::new(-1.0, 0.0, 0.0))),
        );
        skel.set_bone_pose(b1, Mat4::from_rotation_x(FRAC_PI_2));

        let dqs = DualQuatSkin::from_skeleton_3d(&mut skel);
        assert_eq!(dqs.len(), 2);

        let verts = [SkinVertexInput {
            position: Vec3::new(1.0, 0.5, 0.0),
            normal: Vec3::Y,
            bone_indices: [1, 0, 0, 0],
            bone_weights: [1.0, 0.0, 0.0, 0.0],
        }];
        let mut out = Vec::with_capacity(4);
        evaluate_dqs_vertex_batch_into(&verts, &dqs, &mut out);
        assert!(out[0].position.distance(Vec3::new(1.0, 0.0, 0.5)) < 1e-4);

        let spline = CatmullRomControlSpline::from_points(vec![
            Vec3::ZERO,
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.0, 3.0, 0.0),
        ]);
        let sol = SplineIkChainSolver::solve_chain(
            &spline,
            &[1.0, 1.0],
            &SplineIkSettings {
                alignment: SplineFitAlignment::SquashStretch(0.5),
                ..Default::default()
            },
        );
        assert!((sol.applied_scale - 0.5).abs() < 1e-5);
        assert!(sol.tip_position.distance(Vec3::new(0.0, 1.0, 0.0)) < 1e-4);
    }
}
