// SPDX-License-Identifier: MPL-2.0
//! Augmented Vertex Block Descent (`AVBD`) solver for infinite-stiffness constraints,
//! extreme (`>= 10,000:1`) stiffness ratios, Coulomb frictional rigid & deformable stacking,
//! two-way rigid-deformable / ragdoll coupling, and OTiS-style volume-preserving
//! Neo-Hookean muscle fibers.
//!
//! Clean-room Rust implementation inspired by:
//! - Giles, Macklin, & Yuksel (SIGGRAPH 2025), *Augmented Vertex Block Descent* (`savant117/avbd-demo3d`)
//! - OTiS-style anisotropic volume-preserving Neo-Hookean skeletal muscle & soft tissue coupling.
//!
//! # Key Properties
//! - **Vertex-level colored Gauss-Seidel block coordinate descent** over Implicit Euler
//!   incremental potential with exact `f64`-conditioned $3\times 3$ nodal and $6\times 6$
//!   rigid-body $LDL^T$ block solves.
//! - **Augmented Lagrangian dual multipliers (`lambda`) & adaptive penalty (`k_p`)**:
//!   solves infinite-stiffness pins, kinematic bone anchors, and robotic/ragdoll limits
//!   with zero XPBD compliance drift.
//! - **Coulomb friction cone** (`||lambda_t|| <= mu * |lambda_n|`) for stick-slip rigid and
//!   deformable stacking on flat and inclined surfaces.
//! - **Adaptive warm-starting** + **deterministic node/color ordering** + canonical FNV-1a digest.

#![forbid(unsafe_code)]

use bevy_math::{DMat3, DVec3, Mat3, Quat, Vec3};
use foreplay_core::causal_field::GaussianKernel3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

mod gaussian_springs;
pub use gaussian_springs::{
    GaussianSpringLink, GaussianSpringNode, GaussianSpringSolution, solve_gaussian_spring_block,
};

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
fn fnv1a_bytes(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(FNV_PRIME);
    }
}

#[inline]
fn fnv1a_f32(h: &mut u64, val: f32) {
    let c = if val == 0.0 { 0.0_f32 } else { val };
    fnv1a_bytes(h, &c.to_bits().to_le_bytes());
}

#[inline]
fn fnv1a_vec3(h: &mut u64, v: Vec3) {
    fnv1a_f32(h, v.x);
    fnv1a_f32(h, v.y);
    fnv1a_f32(h, v.z);
}

#[inline]
fn fnv1a_quat(h: &mut u64, q: Quat) {
    fnv1a_f32(h, q.x);
    fnv1a_f32(h, q.y);
    fnv1a_f32(h, q.z);
    fnv1a_f32(h, q.w);
}

/// Stiffness specification for AVBD constraints.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AvbdStiffness {
    /// Finite elastic stiffness (e.g. `N/m` for springs/tendons).
    Finite(f32),
    /// Infinite-stiffness hard constraint enforced via Augmented Lagrangian dual multipliers.
    Infinite,
}

impl AvbdStiffness {
    /// Returns `true` when this constraint is infinitely stiff (`Infinite` or non-finite/huge).
    #[must_use]
    pub fn is_hard(self) -> bool {
        match self {
            Self::Infinite => true,
            Self::Finite(k) => !k.is_finite() || k >= 1.0e12,
        }
    }

    /// Returns the finite stiffness cap or initial penalty seed.
    #[must_use]
    pub fn as_finite_or(self, fallback: f32) -> f32 {
        match self {
            Self::Infinite => fallback,
            Self::Finite(k) => k.max(0.0),
        }
    }
}

/// Warm-starting strategy across simulation frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AvbdWarmStartMode {
    /// Cold start at inertial prediction with zeroed multipliers.
    None,
    /// Adaptive acceleration warm-start + decayed dual multipliers & penalties (SIGGRAPH 2025).
    #[default]
    AdaptiveDual,
}

/// Solver configuration for [`AvbdWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AvbdConfig {
    /// Uniform gravity acceleration (`m/s^2`, default `(0, -9.81, 0)`).
    pub gravity: Vec3,
    /// Substeps per frame (`>= 1`).
    pub substeps: u32,
    /// Colored Gauss-Seidel primal iterations per substep (`>= 1`).
    pub primal_iterations: u32,
    /// Augmented Lagrangian outer dual-update passes per substep (`>= 1`).
    pub dual_iterations: u32,
    /// Initial penalty stiffness for hard constraints (`N/m`).
    pub initial_penalty: f32,
    /// Minimum adaptive penalty stiffness (`N/m`).
    pub min_penalty: f32,
    /// Maximum adaptive penalty stiffness (`N/m`).
    pub max_penalty: f32,
    /// Penalty growth factor (`beta > 1.0`) when residual fails to shrink sufficiently.
    pub penalty_growth: f32,
    /// Residual decrease ratio required to skip penalty escalation (`gamma_tol in (0, 1)`).
    pub residual_shrink_ratio: f32,
    /// Warm-start strategy.
    pub warm_start: AvbdWarmStartMode,
    /// Multiplier decay factor applied at the start of a step during warm-starting.
    pub dual_warm_decay: f32,
    /// Penalty decay factor applied at the start of a step during warm-starting.
    pub penalty_warm_decay: f32,
    /// Stick-slip velocity/displacement regularization radius (`m`) for Coulomb friction.
    pub friction_eps: f32,
    /// Optional global horizontal ground plane height (`Y`).
    pub floor_y: Option<f32>,
    /// Default friction coefficient against the global floor plane.
    pub floor_friction: f32,
}

impl Default for AvbdConfig {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            substeps: 2,
            primal_iterations: 6,
            dual_iterations: 4,
            initial_penalty: 5_000.0,
            min_penalty: 500.0,
            max_penalty: 1.0e9,
            penalty_growth: 2.0,
            residual_shrink_ratio: 0.5,
            warm_start: AvbdWarmStartMode::AdaptiveDual,
            dual_warm_decay: 0.92,
            penalty_warm_decay: 0.90,
            friction_eps: 1.0e-4,
            floor_y: Some(0.0),
            floor_friction: 0.6,
        }
    }
}

/// A 3-DOF particle/vertex node simulated by [`AvbdWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AvbdNode {
    pub position: Vec3,
    pub prev_position: Vec3,
    pub rest_position: Vec3,
    pub velocity: Vec3,
    pub prev_velocity: Vec3,
    pub mass: f32,
    pub inv_mass: f32,
    pub external_force: Vec3,
    pub damping: f32,
    pub radius: f32,
    pub friction: f32,
    pub color: u32,
}

impl AvbdNode {
    /// Constructs a dynamic node with positive mass `mass_kg`.
    #[must_use]
    pub fn dynamic(position: Vec3, mass_kg: f32) -> Self {
        let m = mass_kg.max(1.0e-5);
        Self {
            position,
            prev_position: position,
            rest_position: position,
            velocity: Vec3::ZERO,
            prev_velocity: Vec3::ZERO,
            mass: m,
            inv_mass: 1.0 / m,
            external_force: Vec3::ZERO,
            damping: 0.02,
            radius: 0.01,
            friction: 0.5,
            color: 0,
        }
    }

    /// Constructs a kinematic/pinned node (`inv_mass = 0`).
    #[must_use]
    pub fn pinned(position: Vec3) -> Self {
        Self {
            position,
            prev_position: position,
            rest_position: position,
            velocity: Vec3::ZERO,
            prev_velocity: Vec3::ZERO,
            mass: 0.0,
            inv_mass: 0.0,
            external_force: Vec3::ZERO,
            damping: 0.0,
            radius: 0.01,
            friction: 0.5,
            color: 0,
        }
    }

    /// Returns `true` if this node is pinned/kinematic (`inv_mass <= 0`).
    #[must_use]
    pub fn is_pinned(&self) -> bool {
        self.inv_mass <= 0.0
    }
}

/// Collision primitive attached to an [`AvbdRigidBody`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AvbdRigidCollider {
    None,
    Sphere { radius: f32 },
    Box { half_extents: Vec3 },
    CapsuleY { half_height: f32, radius: f32 },
}

impl AvbdRigidCollider {
    /// Evaluates `(outward_unit_normal, signed_distance)` in world space at `world_point`.
    #[must_use]
    pub fn eval_sdf(self, body_pos: Vec3, body_rot: Quat, world_point: Vec3) -> (Vec3, f32) {
        let rel = world_point - body_pos;
        let local_p = body_rot.conjugate() * rel;
        match self {
            Self::None => (Vec3::Y, f32::INFINITY),
            Self::Sphere { radius } => {
                let d = local_p.length();
                let n_local = if d > 1.0e-7 { local_p / d } else { Vec3::Y };
                (
                    (body_rot * n_local).normalize_or(Vec3::Y),
                    d - radius.max(0.0),
                )
            }
            Self::Box { half_extents } => {
                let he = half_extents.max(Vec3::ZERO);
                let q = local_p.abs() - he;
                let sgn = Vec3::new(
                    if local_p.x >= 0.0 { 1.0 } else { -1.0 },
                    if local_p.y >= 0.0 { 1.0 } else { -1.0 },
                    if local_p.z >= 0.0 { 1.0 } else { -1.0 },
                );
                let out = q.max(Vec3::ZERO);
                let out_d = out.length();
                let (dist, n_local) = if out_d > 1.0e-7 {
                    (out_d, sgn * (out / out_d))
                } else if q.x >= q.y && q.x >= q.z {
                    (q.x, Vec3::new(sgn.x, 0.0, 0.0))
                } else if q.y >= q.z {
                    (q.y, Vec3::new(0.0, sgn.y, 0.0))
                } else {
                    (q.z, Vec3::new(0.0, 0.0, sgn.z))
                };
                ((body_rot * n_local).normalize_or(Vec3::Y), dist)
            }
            Self::CapsuleY {
                half_height,
                radius,
            } => {
                let hh = half_height.max(0.0);
                let clamped_y = local_p.y.clamp(-hh, hh);
                let axis_pt = Vec3::new(0.0, clamped_y, 0.0);
                let delta = local_p - axis_pt;
                let d = delta.length();
                let n_local = if d > 1.0e-7 { delta / d } else { Vec3::X };
                (
                    (body_rot * n_local).normalize_or(Vec3::Y),
                    d - radius.max(0.0),
                )
            }
        }
    }

    /// Stack-allocated variant of [`Self::support_corners_local`] avoiding per-body heap traffic.
    #[inline]
    fn support_corners_array(self) -> ([Vec3; 8], usize) {
        let mut corners = [Vec3::ZERO; 8];
        match self {
            Self::None => (corners, 0),
            Self::Sphere { radius } => {
                corners[0] = Vec3::new(0.0, -radius.max(0.0), 0.0);
                (corners, 1)
            }
            Self::Box { half_extents } => {
                let he = half_extents.max(Vec3::ZERO);
                let mut idx = 0;
                for sx in [-1.0_f32, 1.0] {
                    for sy in [-1.0_f32, 1.0] {
                        for sz in [-1.0_f32, 1.0] {
                            corners[idx] = Vec3::new(sx * he.x, sy * he.y, sz * he.z);
                            idx += 1;
                        }
                    }
                }
                (corners, 8)
            }
            Self::CapsuleY {
                half_height,
                radius,
            } => {
                let r = radius.max(0.0);
                let hh = half_height.max(0.0);
                corners[0] = Vec3::new(0.0, -(hh + r), 0.0);
                corners[1] = Vec3::new(0.0, hh + r, 0.0);
                (corners, 2)
            }
        }
    }

    /// Generates local contact sample vertices on the collider hull for planar/rigid contact.
    #[must_use]
    pub fn support_corners_local(self) -> Vec<Vec3> {
        let (corners, len) = self.support_corners_array();
        corners[..len].to_vec()
    }
}

/// 6-DOF rigid body simulated inside [`AvbdWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AvbdRigidBody {
    pub position: Vec3,
    pub prev_position: Vec3,
    pub orientation: Quat,
    pub prev_orientation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub mass: f32,
    pub inv_mass: f32,
    pub inertia_diag: Vec3,
    pub inv_inertia_diag: Vec3,
    pub external_force: Vec3,
    pub external_torque: Vec3,
    pub collider: AvbdRigidCollider,
    pub friction: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub is_kinematic: bool,
}

impl AvbdRigidBody {
    /// Creates a dynamic box rigid body with analytically computed inertia tensor.
    #[must_use]
    pub fn dynamic_box(position: Vec3, half_extents: Vec3, mass_kg: f32) -> Self {
        let m = mass_kg.max(1.0e-4);
        let sx = (2.0 * half_extents.x).max(0.02);
        let sy = (2.0 * half_extents.y).max(0.02);
        let sz = (2.0 * half_extents.z).max(0.02);
        let inertia = Vec3::new(
            (m / 12.0) * (sy * sy + sz * sz),
            (m / 12.0) * (sx * sx + sz * sz),
            (m / 12.0) * (sx * sx + sy * sy),
        )
        .max(Vec3::splat(1.0e-5));
        Self {
            position,
            prev_position: position,
            orientation: Quat::IDENTITY,
            prev_orientation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass: m,
            inv_mass: 1.0 / m,
            inertia_diag: inertia,
            inv_inertia_diag: Vec3::ONE / inertia,
            external_force: Vec3::ZERO,
            external_torque: Vec3::ZERO,
            collider: AvbdRigidCollider::Box { half_extents },
            friction: 0.6,
            linear_damping: 0.02,
            angular_damping: 0.05,
            is_kinematic: false,
        }
    }

    /// Creates a dynamic sphere rigid body with solid-sphere inertia $I = \frac{2}{5} m r^2$.
    #[must_use]
    pub fn dynamic_sphere(position: Vec3, radius: f32, mass_kg: f32) -> Self {
        let m = mass_kg.max(1.0e-4);
        let r = radius.max(0.01);
        let i_scalar = (0.4 * m * r * r).max(1.0e-5);
        let inertia = Vec3::splat(i_scalar);
        Self {
            position,
            prev_position: position,
            orientation: Quat::IDENTITY,
            prev_orientation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass: m,
            inv_mass: 1.0 / m,
            inertia_diag: inertia,
            inv_inertia_diag: Vec3::ONE / inertia,
            external_force: Vec3::ZERO,
            external_torque: Vec3::ZERO,
            collider: AvbdRigidCollider::Sphere { radius: r },
            friction: 0.5,
            linear_damping: 0.02,
            angular_damping: 0.05,
            is_kinematic: false,
        }
    }

    /// Creates a kinematic (infinite-mass) rigid body, e.g. for an animated skeleton bone.
    #[must_use]
    pub fn kinematic(position: Vec3, orientation: Quat, collider: AvbdRigidCollider) -> Self {
        Self {
            position,
            prev_position: position,
            orientation: orientation.normalize(),
            prev_orientation: orientation.normalize(),
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass: 0.0,
            inv_mass: 0.0,
            inertia_diag: Vec3::ZERO,
            inv_inertia_diag: Vec3::ZERO,
            external_force: Vec3::ZERO,
            external_torque: Vec3::ZERO,
            collider,
            friction: 0.6,
            linear_damping: 0.0,
            angular_damping: 0.0,
            is_kinematic: true,
        }
    }

    /// Transforms a body-local offset into world space.
    #[must_use]
    pub fn world_point(&self, local_offset: Vec3) -> Vec3 {
        self.position + self.orientation * local_offset
    }

    /// World-space 3x3 inertia tensor $I_w = R \operatorname{diag}(I_{\text{local}}) R^T$.
    #[must_use]
    fn world_inertia_dmat3(&self) -> DMat3 {
        let r = DMat3::from_quat(self.orientation.as_dquat());
        let diag = DMat3::from_diagonal(self.inertia_diag.as_dvec3());
        r * diag * r.transpose()
    }
}

/// A stationary Gaussian potential supplying acceleration in the AVBD fixed step.
#[derive(Clone, Copy, Debug)]
pub struct GaussianGravityField {
    kernel: GaussianKernel3,
    potential_m2_s2: f64,
}

impl GaussianGravityField {
    /// Negative potential attracts toward the center, positive potential repels.
    /// Rejects amplitudes whose analytic acceleration bound exceeds the authored limit.
    #[must_use]
    pub fn new(
        kernel: GaussianKernel3,
        potential_m2_s2: f64,
        max_acceleration_mps2: f32,
    ) -> Option<Self> {
        if !potential_m2_s2.is_finite()
            || !max_acceleration_mps2.is_finite()
            || max_acceleration_mps2 < 0.0
            || potential_m2_s2.abs() * kernel.max_gradient_per_m()
                > f64::from(max_acceleration_mps2)
        {
            return None;
        }
        Some(Self {
            kernel,
            potential_m2_s2,
        })
    }

    fn acceleration_at(self, position: Vec3) -> DVec3 {
        self.kernel
            .value_and_gradient(position)
            .map_or(DVec3::ZERO, |(_, gradient)| {
                -self.potential_m2_s2 * gradient
            })
    }
}

fn gaussian_gravity_at(position: Vec3, fields: &[GaussianGravityField]) -> DVec3 {
    fields
        .iter()
        .map(|field| field.acceleration_at(position))
        .sum()
}

fn gaussian_rigid_load(body: &AvbdRigidBody, fields: &[GaussianGravityField]) -> (Vec3, DVec3) {
    if fields.is_empty() {
        return (Vec3::ZERO, DVec3::ZERO);
    }
    let AvbdRigidCollider::Box { half_extents } = body.collider else {
        return (
            gaussian_gravity_at(body.position, fields).as_vec3(),
            DVec3::ZERO,
        );
    };
    // Two-point Gauss–Legendre integration along each local box axis.
    let offset = half_extents / 3.0_f32.sqrt();
    let mut acceleration = DVec3::ZERO;
    let mut torque = DVec3::ZERO;
    for x in [-offset.x, offset.x] {
        for y in [-offset.y, offset.y] {
            for z in [-offset.z, offset.z] {
                let arm = body.orientation * Vec3::new(x, y, z);
                let local_acceleration = gaussian_gravity_at(body.position + arm, fields);
                acceleration += local_acceleration;
                torque += arm.as_dvec3().cross(local_acceleration);
            }
        }
    }
    (
        (acceleration / 8.0).as_vec3(),
        torque * (f64::from(body.mass) / 8.0),
    )
}

/// Pairwise or hard distance constraint between two [`AvbdNode`]s.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AvbdDistanceConstraint {
    pub a: usize,
    pub b: usize,
    pub rest_length: f32,
    pub stiffness: AvbdStiffness,
    /// When `true`, behaves like an inextensible tether (`||x_a - x_b|| <= rest_length`).
    pub unilateral_max: bool,
    pub lambda: f32,
    pub penalty: f32,
    prev_residual: f32,
}

impl AvbdDistanceConstraint {
    /// Creates a bilateral or unilateral distance constraint.
    #[must_use]
    pub fn new(a: usize, b: usize, rest_length: f32, stiffness: AvbdStiffness) -> Self {
        Self {
            a,
            b,
            rest_length: rest_length.max(0.0),
            stiffness,
            unilateral_max: false,
            lambda: 0.0,
            penalty: stiffness.as_finite_or(5_000.0).max(1.0),
            prev_residual: 0.0,
        }
    }
}

/// Kinematic bone anchor or hard world pin on an [`AvbdNode`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AvbdPinConstraint {
    pub node: usize,
    pub target: Vec3,
    pub stiffness: AvbdStiffness,
    pub lambda: Vec3,
    pub penalty: f32,
    prev_residual: f32,
}

impl AvbdPinConstraint {
    /// Creates a hard or compliant 3D pin anchor at `target`.
    #[must_use]
    pub fn new(node: usize, target: Vec3, stiffness: AvbdStiffness) -> Self {
        Self {
            node,
            target,
            stiffness,
            lambda: Vec3::ZERO,
            penalty: stiffness.as_finite_or(10_000.0).max(1.0),
            prev_residual: 0.0,
        }
    }
}

/// Two-way coupling constraint tying an [`AvbdNode`] (garment/tendon/tissue) to a local point on
/// an [`AvbdRigidBody`] (skeleton bone or dynamic rigid body).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AvbdRigidAttachConstraint {
    pub node: usize,
    pub body: usize,
    pub local_anchor: Vec3,
    pub stiffness: AvbdStiffness,
    pub lambda: Vec3,
    pub penalty: f32,
    prev_residual: f32,
}

impl AvbdRigidAttachConstraint {
    /// Creates a two-way vertex-to-rigid attachment at `local_anchor`.
    #[must_use]
    pub fn new(node: usize, body: usize, local_anchor: Vec3, stiffness: AvbdStiffness) -> Self {
        Self {
            node,
            body,
            local_anchor,
            stiffness,
            lambda: Vec3::ZERO,
            penalty: stiffness.as_finite_or(10_000.0).max(1.0),
            prev_residual: 0.0,
        }
    }
}

/// 6-DOF ball-socket + angular cone limit joint between two [`AvbdRigidBody`]s
/// (for ragdoll limbs, robotic actuators, or rigid chains).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AvbdRigidJointConstraint {
    pub body_a: usize,
    pub body_b: usize,
    pub local_anchor_a: Vec3,
    pub local_anchor_b: Vec3,
    /// Unit twist/bone axis in `body_a` local frame.
    pub axis_local_a: Vec3,
    /// Unit twist/bone axis in `body_b` local frame.
    pub axis_local_b: Vec3,
    /// Optional cone angle limit (`radians`); `None` disables angular limit.
    pub max_cone_angle_rad: Option<f32>,
    pub stiffness: AvbdStiffness,
    pub lambda_pos: Vec3,
    pub penalty_pos: f32,
    pub lambda_ang: Vec3,
    pub penalty_ang: f32,
    prev_pos_residual: f32,
    prev_ang_residual: f32,
}

impl AvbdRigidJointConstraint {
    /// Creates a ball-socket joint (optionally with an angular cone limit).
    #[must_use]
    pub fn ball_socket(
        body_a: usize,
        body_b: usize,
        local_anchor_a: Vec3,
        local_anchor_b: Vec3,
        stiffness: AvbdStiffness,
    ) -> Self {
        let p = stiffness.as_finite_or(10_000.0).max(1.0);
        Self {
            body_a,
            body_b,
            local_anchor_a,
            local_anchor_b,
            axis_local_a: Vec3::Y,
            axis_local_b: Vec3::Y,
            max_cone_angle_rad: None,
            stiffness,
            lambda_pos: Vec3::ZERO,
            penalty_pos: p,
            lambda_ang: Vec3::ZERO,
            penalty_ang: p,
            prev_pos_residual: 0.0,
            prev_ang_residual: 0.0,
        }
    }

    /// Attaches a cone swing limit around `(axis_local_a, axis_local_b)`.
    #[must_use]
    pub fn with_cone_limit(
        mut self,
        axis_local_a: Vec3,
        axis_local_b: Vec3,
        max_cone_angle_rad: f32,
    ) -> Self {
        self.axis_local_a = axis_local_a.normalize_or(Vec3::Y);
        self.axis_local_b = axis_local_b.normalize_or(Vec3::Y);
        self.max_cone_angle_rad = Some(max_cone_angle_rad.clamp(0.0, std::f32::consts::PI));
        self
    }
}

/// OTiS-style volume-preserving Stable Neo-Hookean tetrahedral tissue & active muscle fiber element.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AvbdTetMuscleElement {
    pub indices: [usize; 4],
    pub dm_inv: Mat3,
    pub rest_volume: f32,
    /// Lamé shear modulus $\mu$ (Pa).
    pub mu: f32,
    /// Volumetric Lamé bulk parameter $\lambda$ (Pa), or `None` for hard AL volume preservation.
    pub lambda_lame: Option<f32>,
    /// Unit rest fiber direction in material space.
    pub fiber_dir_rest: Vec3,
    /// Muscle fiber longitudinal stiffness (Pa).
    pub fiber_stiffness: f32,
    /// Active contraction level in `[0.0, 1.0]` (0 = relaxed, 1 = max contraction).
    pub activation: f32,
    /// Fractional fiber shortening at `activation = 1.0` (e.g. `0.25` -> target stretch `0.75`).
    pub max_contraction: f32,
    /// Augmented Lagrangian dual multiplier on $C_{\text{vol}} = \det(F) - 1$.
    pub lambda_vol: f32,
    /// Adaptive volumetric penalty stiffness.
    pub penalty_vol: f32,
}

impl AvbdTetMuscleElement {
    /// Constructs an OTiS-style Neo-Hookean + muscle fiber element from rest vertex positions.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_rest_positions(
        indices: [usize; 4],
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        youngs_modulus: f32,
        poissons_ratio: f32,
        fiber_dir_rest: Vec3,
        fiber_stiffness: f32,
    ) -> Option<Self> {
        let dm = Mat3::from_cols(p1 - p0, p2 - p0, p3 - p0);
        let det = dm.determinant();
        let rest_volume = (det / 6.0).abs();
        if !rest_volume.is_finite() || rest_volume <= 1.0e-10 {
            return None;
        }
        let dm_inv = dm.inverse();
        let e = youngs_modulus.max(1.0);
        let nu = poissons_ratio.clamp(0.0, 0.499);
        let mu = e / (2.0 * (1.0 + nu));
        let lambda_lame = if nu >= 0.495 {
            None // Near-incompressible: enforce J=1 via hard Augmented Lagrangian multiplier
        } else {
            Some((e * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu)))
        };
        let init_kp = lambda_lame.unwrap_or(e * 4.0).max(mu * 2.0);
        Some(Self {
            indices,
            dm_inv,
            rest_volume,
            mu,
            lambda_lame,
            fiber_dir_rest: fiber_dir_rest.normalize_or(Vec3::Y),
            fiber_stiffness: fiber_stiffness.max(0.0),
            activation: 0.0,
            max_contraction: 0.30,
            lambda_vol: 0.0,
            penalty_vol: init_kp,
        })
    }

    /// Computes deformation gradient $F = D_s D_m^{-1}$.
    #[must_use]
    pub fn deformation_gradient(&self, nodes: &[AvbdNode]) -> Mat3 {
        let p0 = nodes[self.indices[0]].position;
        let p1 = nodes[self.indices[1]].position;
        let p2 = nodes[self.indices[2]].position;
        let p3 = nodes[self.indices[3]].position;
        Mat3::from_cols(p1 - p0, p2 - p0, p3 - p0) * self.dm_inv
    }

    /// Computes $\det(F)$ (current-to-rest volume ratio).
    #[must_use]
    pub fn det_f(&self, nodes: &[AvbdNode]) -> f32 {
        self.deformation_gradient(nodes).determinant()
    }
}

/// Active Coulomb frictional contact constraint used during a substep.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AvbdContactConstraint {
    pub kind: AvbdContactKind,
    pub normal: Vec3,
    pub friction: f32,
    pub lambda_n: f32,
    pub penalty_n: f32,
    pub lambda_t: Vec3,
    pub penalty_t: f32,
}

/// Contact participant pair variants.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AvbdContactKind {
    NodePlane {
        node: usize,
        plane_y: f32,
    },
    NodeInclinedPlane {
        node: usize,
        plane_point: Vec3,
        plane_normal: Vec3,
    },
    NodeRigid {
        node: usize,
        body: usize,
        local_anchor: Vec3,
    },
    RigidPlane {
        body: usize,
        local_point: Vec3,
        plane_point: Vec3,
        plane_normal: Vec3,
    },
    RigidRigid {
        body_a: usize,
        body_b: usize,
        local_point_a: Vec3,
        local_point_b: Vec3,
    },
}

/// Optional inclined static half-space plane in [`AvbdWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AvbdStaticPlane {
    pub point: Vec3,
    pub normal: Vec3,
    pub friction: f32,
}

/// Telemetry returned by [`AvbdWorld::step`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct AvbdStepReport {
    pub substeps: u32,
    pub color_count: usize,
    pub active_contacts: usize,
    pub max_constraint_residual: f32,
    pub max_penalty: f32,
}

/// Flat Compressed Sparse Row adjacency table reused across steps without inner `Vec` churn.
#[derive(Debug, Clone)]
struct FlatCsr<T> {
    offsets: Vec<usize>,
    data: Vec<T>,
}

impl<T> Default for FlatCsr<T> {
    fn default() -> Self {
        Self {
            offsets: Vec::new(),
            data: Vec::new(),
        }
    }
}

impl<T: Copy + Default> FlatCsr<T> {
    #[inline]
    fn slice(&self, row: usize) -> &[T] {
        let start = self.offsets[row];
        let end = self.offsets[row + 1];
        &self.data[start..end]
    }

    fn begin_build(&mut self, num_rows: usize) {
        self.offsets.clear();
        self.offsets.resize(num_rows + 1, 0);
    }

    #[inline]
    fn count_row(&mut self, row: usize) {
        self.offsets[row + 1] += 1;
    }

    fn finish_counts(&mut self, cursor: &mut Vec<usize>) {
        let mut sum = 0_usize;
        for off in &mut self.offsets {
            sum += *off;
            *off = sum;
        }
        self.data.clear();
        self.data.resize(sum, T::default());
        cursor.clear();
        cursor.extend_from_slice(&self.offsets[..self.offsets.len() - 1]);
    }

    #[inline]
    fn push_entry(&mut self, cursor: &mut [usize], row: usize, value: T) {
        let pos = cursor[row];
        self.data[pos] = value;
        cursor[row] = pos + 1;
    }
}

#[inline]
fn mix_topology_usize(mut h: u64, v: usize) -> u64 {
    h ^= (v as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    h = h.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Cached flat CSR constraint-to-DOF adjacency tables invalidated on any topology or
/// in-place constraint endpoint mutation via a zero-alloc O(C) 64-bit fingerprint.
#[derive(Debug, Clone)]
struct AvbdTopologyCache {
    topology_dirty: bool,
    built_color_fp: Option<u64>,
    built_csr_fp: Option<u64>,
    node_dist: FlatCsr<usize>,
    node_pins: FlatCsr<usize>,
    node_tets: FlatCsr<(usize, usize)>,
    node_attaches: FlatCsr<usize>,
    body_attaches: FlatCsr<usize>,
    body_joints: FlatCsr<usize>,
    build_cursor: Vec<usize>,
}

impl Default for AvbdTopologyCache {
    fn default() -> Self {
        Self {
            topology_dirty: true,
            built_color_fp: None,
            built_csr_fp: None,
            node_dist: FlatCsr::default(),
            node_pins: FlatCsr::default(),
            node_tets: FlatCsr::default(),
            node_attaches: FlatCsr::default(),
            body_attaches: FlatCsr::default(),
            body_joints: FlatCsr::default(),
            build_cursor: Vec::new(),
        }
    }
}

impl PartialEq for AvbdTopologyCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

#[derive(Debug, Clone, Copy)]
struct SapAabbEntry {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    min_z: f64,
    max_z: f64,
    idx: usize,
}

/// Reusable per-step scratch buffers (zero steady-state heap reallocations after warmup).
#[derive(Debug, Clone, Default)]
struct AvbdStepScratch {
    y_nodes: Vec<Vec3>,
    y_body_pos: Vec<Vec3>,
    y_body_rot: Vec<Quat>,
    contacts: Vec<AvbdContactConstraint>,
    node_contacts: FlatCsr<usize>,
    body_contacts: FlatCsr<usize>,
    csr_cursor: Vec<usize>,
    sap_nodes: Vec<SapAabbEntry>,
    sap_bodies: Vec<SapAabbEntry>,
    nonfinite_nodes: Vec<usize>,
    nonfinite_bodies: Vec<usize>,
    candidate_pairs: Vec<(usize, usize)>,
}

impl PartialEq for AvbdStepScratch {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Unified Augmented Vertex Block Descent (`AVBD`) physics world.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AvbdWorld {
    pub config: AvbdConfig,
    pub nodes: Vec<AvbdNode>,
    pub bodies: Vec<AvbdRigidBody>,
    pub distance_constraints: Vec<AvbdDistanceConstraint>,
    pub pin_constraints: Vec<AvbdPinConstraint>,
    pub rigid_attachments: Vec<AvbdRigidAttachConstraint>,
    pub rigid_joints: Vec<AvbdRigidJointConstraint>,
    pub tet_muscles: Vec<AvbdTetMuscleElement>,
    pub static_planes: Vec<AvbdStaticPlane>,
    color_buckets: Vec<Vec<usize>>,
    colors_dirty: bool,
    prev_step_dt: f32,
    #[serde(skip)]
    csr_cache: AvbdTopologyCache,
    #[serde(skip)]
    step_scratch: AvbdStepScratch,
}

impl Default for AvbdWorld {
    fn default() -> Self {
        Self::new(AvbdConfig::default())
    }
}

impl AvbdWorld {
    /// Creates an empty AVBD simulation world.
    #[must_use]
    pub fn new(config: AvbdConfig) -> Self {
        Self {
            config,
            nodes: Vec::new(),
            bodies: Vec::new(),
            distance_constraints: Vec::new(),
            pin_constraints: Vec::new(),
            rigid_attachments: Vec::new(),
            rigid_joints: Vec::new(),
            tet_muscles: Vec::new(),
            static_planes: Vec::new(),
            color_buckets: Vec::new(),
            colors_dirty: true,
            prev_step_dt: 0.0,
            csr_cache: AvbdTopologyCache::default(),
            step_scratch: AvbdStepScratch::default(),
        }
    }

    /// Adds a vertex node and returns its index.
    pub fn add_node(&mut self, node: AvbdNode) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(node);
        self.colors_dirty = true;
        self.csr_cache.topology_dirty = true;
        idx
    }

    /// Adds a 6-DOF rigid body and returns its index.
    pub fn add_body(&mut self, body: AvbdRigidBody) -> usize {
        let idx = self.bodies.len();
        self.bodies.push(body);
        self.csr_cache.topology_dirty = true;
        idx
    }

    /// Adds a distance constraint (returns constraint index).
    pub fn add_distance_constraint(&mut self, mut c: AvbdDistanceConstraint) -> usize {
        if c.stiffness.is_hard() {
            c.penalty = c.penalty.max(self.config.initial_penalty);
        }
        let idx = self.distance_constraints.len();
        self.distance_constraints.push(c);
        self.colors_dirty = true;
        self.csr_cache.topology_dirty = true;
        idx
    }

    /// Adds a pin / kinematic bone anchor constraint.
    pub fn add_pin_constraint(&mut self, mut c: AvbdPinConstraint) -> usize {
        if c.stiffness.is_hard() {
            c.penalty = c.penalty.max(self.config.initial_penalty);
        }
        let idx = self.pin_constraints.len();
        self.pin_constraints.push(c);
        self.csr_cache.topology_dirty = true;
        idx
    }

    /// Adds a two-way vertex-to-rigid attachment constraint.
    pub fn add_rigid_attachment(&mut self, mut c: AvbdRigidAttachConstraint) -> usize {
        if c.stiffness.is_hard() {
            c.penalty = c.penalty.max(self.config.initial_penalty);
        }
        let idx = self.rigid_attachments.len();
        self.rigid_attachments.push(c);
        self.csr_cache.topology_dirty = true;
        idx
    }

    /// Adds a 6-DOF rigid-to-rigid joint constraint.
    pub fn add_rigid_joint(&mut self, mut j: AvbdRigidJointConstraint) -> usize {
        if j.stiffness.is_hard() {
            j.penalty_pos = j.penalty_pos.max(self.config.initial_penalty);
            j.penalty_ang = j.penalty_ang.max(self.config.initial_penalty);
        }
        let idx = self.rigid_joints.len();
        self.rigid_joints.push(j);
        self.csr_cache.topology_dirty = true;
        idx
    }

    /// Adds an OTiS-style tetrahedral muscle/tissue element, distributing element mass
    /// (`density_kg_m3 * rest_volume / 4`) if requested (`add_element_mass`).
    pub fn add_tet_muscle(
        &mut self,
        elem: AvbdTetMuscleElement,
        density_kg_m3: Option<f32>,
    ) -> usize {
        if let Some(rho) = density_kg_m3 {
            let qm = 0.25 * elem.rest_volume * rho.max(1.0);
            for &vi in &elem.indices {
                if let Some(node) = self.nodes.get_mut(vi)
                    && !node.is_pinned()
                {
                    node.mass += qm;
                    node.inv_mass = 1.0 / node.mass.max(1.0e-5);
                }
            }
        }
        let idx = self.tet_muscles.len();
        self.tet_muscles.push(elem);
        self.colors_dirty = true;
        self.csr_cache.topology_dirty = true;
        idx
    }

    /// Adds a static half-space plane for frictional stacking / slope testing.
    pub fn add_static_plane(&mut self, point: Vec3, normal: Vec3, friction: f32) {
        self.static_planes.push(AvbdStaticPlane {
            point,
            normal: normal.normalize_or(Vec3::Y),
            friction: friction.clamp(0.0, 2.0),
        });
    }

    /// Assigns deterministic greedy graph colors over all vertex-coupled constraints so
    /// vertices sharing a distance constraint or tet element never share a color bucket.
    pub fn rebuild_deterministic_coloring(&mut self) -> usize {
        let n = self.nodes.len();
        let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];

        for c in &self.distance_constraints {
            if c.a < n && c.b < n && c.a != c.b {
                adj[c.a].insert(c.b);
                adj[c.b].insert(c.a);
            }
        }
        for tet in &self.tet_muscles {
            for a_k in 0..4 {
                for b_k in (a_k + 1)..4 {
                    let u = tet.indices[a_k];
                    let v = tet.indices[b_k];
                    if u < n && v < n && u != v {
                        adj[u].insert(v);
                        adj[v].insert(u);
                    }
                }
            }
        }

        let mut node_color = vec![u32::MAX; n];
        let mut used = Vec::<bool>::new();
        let mut max_color = 0_usize;

        // Deterministic vertex-order greedy coloring (smallest available color >= 0).
        for u in 0..n {
            used.clear();
            for &v in &adj[u] {
                let cv = node_color[v];
                if cv != u32::MAX {
                    let ci = cv as usize;
                    if ci >= used.len() {
                        used.resize(ci + 1, false);
                    }
                    used[ci] = true;
                }
            }
            let mut chosen = 0_usize;
            while chosen < used.len() && used[chosen] {
                chosen += 1;
            }
            node_color[u] = chosen as u32;
            self.nodes[u].color = chosen as u32;
            max_color = max_color.max(chosen + 1);
        }

        self.color_buckets.clear();
        self.color_buckets.resize_with(max_color, Vec::new);
        for (i, &c) in node_color.iter().enumerate() {
            if c != u32::MAX {
                self.color_buckets[c as usize].push(i);
            }
        }
        self.colors_dirty = false;
        let (color_fp, _) = self.topology_fingerprints();
        self.csr_cache.built_color_fp = Some(color_fp);
        self.color_buckets.len()
    }

    /// Returns the deterministic 64-bit FNV-1a digest of all node and rigid body states.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        for n in &self.nodes {
            fnv1a_vec3(&mut h, n.position);
            fnv1a_vec3(&mut h, n.velocity);
            fnv1a_bytes(&mut h, &n.color.to_le_bytes());
        }
        for b in &self.bodies {
            fnv1a_vec3(&mut h, b.position);
            fnv1a_quat(&mut h, b.orientation);
            fnv1a_vec3(&mut h, b.linear_velocity);
            fnv1a_vec3(&mut h, b.angular_velocity);
        }
        h
    }

    /// Advances the entire coupled deformable + rigid + muscle simulation by `dt` seconds.
    pub fn step(&mut self, dt: f32) -> AvbdStepReport {
        self.step_with_gaussian_gravity(dt, &[])
    }

    /// Computes zero-alloc O(C) 64-bit integer fingerprints over `(color_graph, full_csr_graph)`
    /// endpoints so any in-place mutation of `pub` constraint Vecs invalidates caches immediately.
    #[inline]
    fn topology_fingerprints(&self) -> (u64, u64) {
        let mut color_fp = mix_topology_usize(0x517c_c1b7_2722_0a95, self.nodes.len());
        color_fp = mix_topology_usize(color_fp, self.distance_constraints.len());
        for c in &self.distance_constraints {
            color_fp = mix_topology_usize(color_fp, c.a);
            color_fp = mix_topology_usize(color_fp, c.b);
        }
        color_fp = mix_topology_usize(color_fp, self.tet_muscles.len());
        for tet in &self.tet_muscles {
            for &vi in &tet.indices {
                color_fp = mix_topology_usize(color_fp, vi);
            }
        }

        let mut csr_fp = mix_topology_usize(color_fp, self.bodies.len());
        csr_fp = mix_topology_usize(csr_fp, self.pin_constraints.len());
        for p in &self.pin_constraints {
            csr_fp = mix_topology_usize(csr_fp, p.node);
        }
        csr_fp = mix_topology_usize(csr_fp, self.rigid_attachments.len());
        for att in &self.rigid_attachments {
            csr_fp = mix_topology_usize(csr_fp, att.node);
            csr_fp = mix_topology_usize(csr_fp, att.body);
        }
        csr_fp = mix_topology_usize(csr_fp, self.rigid_joints.len());
        for j in &self.rigid_joints {
            csr_fp = mix_topology_usize(csr_fp, j.body_a);
            csr_fp = mix_topology_usize(csr_fp, j.body_b);
        }
        (color_fp, csr_fp)
    }

    /// Rebuilds the cached flat CSR constraint adjacency tables in deterministic order.
    fn rebuild_topology_csr(&mut self, csr_fp: u64) {
        let n_nodes = self.nodes.len();
        let n_bodies = self.bodies.len();
        let csr = &mut self.csr_cache;

        csr.node_dist.begin_build(n_nodes);
        for c in &self.distance_constraints {
            if c.a < n_nodes {
                csr.node_dist.count_row(c.a);
            }
            if c.b < n_nodes {
                csr.node_dist.count_row(c.b);
            }
        }
        csr.node_dist.finish_counts(&mut csr.build_cursor);
        for (ci, c) in self.distance_constraints.iter().enumerate() {
            if c.a < n_nodes {
                csr.node_dist.push_entry(&mut csr.build_cursor, c.a, ci);
            }
            if c.b < n_nodes {
                csr.node_dist.push_entry(&mut csr.build_cursor, c.b, ci);
            }
        }

        csr.node_pins.begin_build(n_nodes);
        for p in &self.pin_constraints {
            if p.node < n_nodes {
                csr.node_pins.count_row(p.node);
            }
        }
        csr.node_pins.finish_counts(&mut csr.build_cursor);
        for (pi, p) in self.pin_constraints.iter().enumerate() {
            if p.node < n_nodes {
                csr.node_pins.push_entry(&mut csr.build_cursor, p.node, pi);
            }
        }

        csr.node_tets.begin_build(n_nodes);
        for tet in &self.tet_muscles {
            for &vi in &tet.indices {
                if vi < n_nodes {
                    csr.node_tets.count_row(vi);
                }
            }
        }
        csr.node_tets.finish_counts(&mut csr.build_cursor);
        for (ti, tet) in self.tet_muscles.iter().enumerate() {
            for (corner, &vi) in tet.indices.iter().enumerate() {
                if vi < n_nodes {
                    csr.node_tets
                        .push_entry(&mut csr.build_cursor, vi, (ti, corner));
                }
            }
        }

        csr.node_attaches.begin_build(n_nodes);
        csr.body_attaches.begin_build(n_bodies);
        for att in &self.rigid_attachments {
            if att.node < n_nodes {
                csr.node_attaches.count_row(att.node);
            }
            if att.body < n_bodies {
                csr.body_attaches.count_row(att.body);
            }
        }
        csr.node_attaches.finish_counts(&mut csr.build_cursor);
        for (ai, att) in self.rigid_attachments.iter().enumerate() {
            if att.node < n_nodes {
                csr.node_attaches
                    .push_entry(&mut csr.build_cursor, att.node, ai);
            }
        }
        csr.body_attaches.finish_counts(&mut csr.build_cursor);
        for (ai, att) in self.rigid_attachments.iter().enumerate() {
            if att.body < n_bodies {
                csr.body_attaches
                    .push_entry(&mut csr.build_cursor, att.body, ai);
            }
        }

        csr.body_joints.begin_build(n_bodies);
        for j in &self.rigid_joints {
            if j.body_a < n_bodies {
                csr.body_joints.count_row(j.body_a);
            }
            if j.body_b < n_bodies {
                csr.body_joints.count_row(j.body_b);
            }
        }
        csr.body_joints.finish_counts(&mut csr.build_cursor);
        for (ji, j) in self.rigid_joints.iter().enumerate() {
            if j.body_a < n_bodies {
                csr.body_joints
                    .push_entry(&mut csr.build_cursor, j.body_a, ji);
            }
            if j.body_b < n_bodies {
                csr.body_joints
                    .push_entry(&mut csr.build_cursor, j.body_b, ji);
            }
        }

        csr.built_csr_fp = Some(csr_fp);
        csr.topology_dirty = false;
    }

    /// Advances the simulation with additional stationary potential fields, sampled each substep.
    pub fn step_with_gaussian_gravity(
        &mut self,
        dt: f32,
        fields: &[GaussianGravityField],
    ) -> AvbdStepReport {
        if !dt.is_finite() || dt <= 0.0 || (self.nodes.is_empty() && self.bodies.is_empty()) {
            return AvbdStepReport::default();
        }
        let (color_fp, csr_fp) = self.topology_fingerprints();
        if self.colors_dirty || self.csr_cache.built_color_fp != Some(color_fp) {
            self.rebuild_deterministic_coloring();
        }
        if self.csr_cache.topology_dirty || self.csr_cache.built_csr_fp != Some(csr_fp) {
            self.rebuild_topology_csr(csr_fp);
        }

        let substeps = self.config.substeps.max(1);
        let h = dt / (substeps as f32);
        let h2 = h * h;
        let inv_h2 = 1.0 / f64::from(h2).max(1.0e-12);

        let mut report = AvbdStepReport {
            substeps,
            color_count: self.color_buckets.len(),
            ..AvbdStepReport::default()
        };

        let n_nodes = self.nodes.len();
        let n_bodies = self.bodies.len();

        // Temporarily take ownership of cached CSR & scratch (O(1) pointer move, zero allocs)
        // so inner block solvers can borrow `&mut self` cleanly without re-allocating.
        let csr = std::mem::take(&mut self.csr_cache);
        let mut scratch = std::mem::take(&mut self.step_scratch);

        for _ in 0..substeps {
            // 1. Warm-start duals & penalties
            self.prepare_substep_warm_start();

            // 2. Inertial targets & adaptive acceleration warm-start
            scratch.y_nodes.clear();
            scratch.y_nodes.resize(n_nodes, Vec3::ZERO);
            for (i, node) in self.nodes.iter_mut().enumerate() {
                node.prev_position = node.position;
                if node.is_pinned() {
                    scratch.y_nodes[i] = node.position;
                    node.velocity = Vec3::ZERO;
                    continue;
                }
                let damp = (-node.damping.max(0.0) * h).exp();
                let v_damped = node.velocity * damp;
                let mut a_ext = self.config.gravity + node.external_force * node.inv_mass;
                if !fields.is_empty() {
                    a_ext += gaussian_gravity_at(node.position, fields).as_vec3();
                }
                let y = node.position + v_damped * h + a_ext * h2;
                scratch.y_nodes[i] = y;

                // Adaptive warm-start: use previous frame's acceleration scaled by alignment with a_ext
                if self.config.warm_start == AvbdWarmStartMode::AdaptiveDual
                    && self.prev_step_dt > 1.0e-6
                {
                    let a_prev = (node.velocity - node.prev_velocity) / self.prev_step_dt;
                    let a_ext_len = a_ext.length();
                    let gamma_warm = if a_ext_len > 1.0e-5 {
                        (a_prev.dot(a_ext) / (a_ext_len * a_ext_len)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    node.position = node.position + v_damped * h + a_ext * (gamma_warm * h2);
                } else {
                    node.position = y;
                }
            }

            scratch.y_body_pos.clear();
            scratch.y_body_pos.resize(n_bodies, Vec3::ZERO);
            scratch.y_body_rot.clear();
            scratch.y_body_rot.resize(n_bodies, Quat::IDENTITY);
            for (bi, body) in self.bodies.iter_mut().enumerate() {
                body.prev_position = body.position;
                body.prev_orientation = body.orientation;
                if body.is_kinematic || body.inv_mass <= 0.0 {
                    scratch.y_body_pos[bi] = body.position;
                    scratch.y_body_rot[bi] = body.orientation;
                    continue;
                }
                let ld = (-body.linear_damping.max(0.0) * h).exp();
                let ad = (-body.angular_damping.max(0.0) * h).exp();
                let v_damped = body.linear_velocity * ld;
                let w_damped = body.angular_velocity * ad;
                let mut a_ext = self.config.gravity + body.external_force * body.inv_mass;
                let mut tau_w = body.external_torque.as_dvec3();
                if !fields.is_empty() {
                    let (field_accel, field_torque) = gaussian_rigid_load(body, fields);
                    a_ext += field_accel;
                    tau_w += field_torque;
                }
                let y_p = body.position + v_damped * h + a_ext * h2;
                let world_i = body.world_inertia_dmat3();
                let w_dot = world_i.inverse() * tau_w;
                let d_theta = w_damped.as_dvec3() * f64::from(h) + w_dot * f64::from(h2);
                let y_q = integrate_rot_dvec3(body.orientation, d_theta);

                scratch.y_body_pos[bi] = y_p;
                scratch.y_body_rot[bi] = y_q;

                body.position = y_p;
                body.orientation = y_q;
            }

            // 3. Broadphase/narrowphase contact generation into reusable scratch buffers
            self.generate_contacts_into(&mut scratch);
            report.active_contacts = scratch.contacts.len();

            // Index contacts per node and per body using reusable flat CSRs (0 reallocs).
            scratch.node_contacts.begin_build(n_nodes);
            scratch.body_contacts.begin_build(n_bodies);
            for ct in &scratch.contacts {
                match ct.kind {
                    AvbdContactKind::NodePlane { node, .. }
                    | AvbdContactKind::NodeInclinedPlane { node, .. } => {
                        if node < n_nodes {
                            scratch.node_contacts.count_row(node);
                        }
                    }
                    AvbdContactKind::NodeRigid { node, body, .. } => {
                        if node < n_nodes {
                            scratch.node_contacts.count_row(node);
                        }
                        if body < n_bodies {
                            scratch.body_contacts.count_row(body);
                        }
                    }
                    AvbdContactKind::RigidPlane { body, .. } => {
                        if body < n_bodies {
                            scratch.body_contacts.count_row(body);
                        }
                    }
                    AvbdContactKind::RigidRigid { body_a, body_b, .. } => {
                        if body_a < n_bodies {
                            scratch.body_contacts.count_row(body_a);
                        }
                        if body_b < n_bodies {
                            scratch.body_contacts.count_row(body_b);
                        }
                    }
                }
            }
            scratch.node_contacts.finish_counts(&mut scratch.csr_cursor);
            for (ci, ct) in scratch.contacts.iter().enumerate() {
                match ct.kind {
                    AvbdContactKind::NodePlane { node, .. }
                    | AvbdContactKind::NodeInclinedPlane { node, .. }
                    | AvbdContactKind::NodeRigid { node, .. } => {
                        if node < n_nodes {
                            scratch
                                .node_contacts
                                .push_entry(&mut scratch.csr_cursor, node, ci);
                        }
                    }
                    AvbdContactKind::RigidPlane { .. } | AvbdContactKind::RigidRigid { .. } => {}
                }
            }
            scratch.body_contacts.finish_counts(&mut scratch.csr_cursor);
            for (ci, ct) in scratch.contacts.iter().enumerate() {
                match ct.kind {
                    AvbdContactKind::NodeRigid { body, .. }
                    | AvbdContactKind::RigidPlane { body, .. } => {
                        if body < n_bodies {
                            scratch
                                .body_contacts
                                .push_entry(&mut scratch.csr_cursor, body, ci);
                        }
                    }
                    AvbdContactKind::RigidRigid { body_a, body_b, .. } => {
                        if body_a < n_bodies {
                            scratch
                                .body_contacts
                                .push_entry(&mut scratch.csr_cursor, body_a, ci);
                        }
                        if body_b < n_bodies {
                            scratch
                                .body_contacts
                                .push_entry(&mut scratch.csr_cursor, body_b, ci);
                        }
                    }
                    AvbdContactKind::NodePlane { .. }
                    | AvbdContactKind::NodeInclinedPlane { .. } => {}
                }
            }

            // 4. Outer Augmented Lagrangian Loop (Primal Colored BCD -> Dual Ascent + Penalty Adapt)
            let dual_iters = self.config.dual_iterations.max(1);
            let primal_iters = self.config.primal_iterations.max(1);

            for _dual_it in 0..dual_iters {
                for _primal_it in 0..primal_iters {
                    // 4a. Colored Gauss-Seidel vertex block descent (3x3 per node)
                    for color_idx in 0..self.color_buckets.len() {
                        let bucket_len = self.color_buckets[color_idx].len();
                        for bi in 0..bucket_len {
                            let i = self.color_buckets[color_idx][bi];
                            if self.nodes[i].is_pinned() {
                                continue;
                            }
                            self.solve_node_block_3x3(
                                i,
                                scratch.y_nodes[i],
                                inv_h2,
                                csr.node_dist.slice(i),
                                csr.node_pins.slice(i),
                                csr.node_attaches.slice(i),
                                csr.node_tets.slice(i),
                                scratch.node_contacts.slice(i),
                                &scratch.contacts,
                            );
                        }
                    }

                    // 4b. 6-DOF Rigid Body Gauss-Seidel block descent (6x6 LDLT per dynamic body)
                    for bi in 0..n_bodies {
                        if self.bodies[bi].is_kinematic || self.bodies[bi].inv_mass <= 0.0 {
                            continue;
                        }
                        self.solve_rigid_block_6x6(
                            bi,
                            scratch.y_body_pos[bi],
                            scratch.y_body_rot[bi],
                            inv_h2,
                            csr.body_attaches.slice(bi),
                            csr.body_joints.slice(bi),
                            scratch.body_contacts.slice(bi),
                            &scratch.contacts,
                        );
                    }
                }

                // 4c. Dual Multiplier Ascent & Adaptive Penalty Update
                let (max_res, max_pen) = self.update_duals_and_penalties(&mut scratch.contacts);
                report.max_constraint_residual = max_res;
                report.max_penalty = max_pen;
            }

            // 5. Velocity & acceleration history update
            for node in &mut self.nodes {
                node.prev_velocity = node.velocity;
                if node.is_pinned() {
                    node.velocity = Vec3::ZERO;
                } else {
                    let v = (node.position - node.prev_position) / h;
                    if v.is_finite() {
                        node.velocity = v;
                    }
                }
            }
            for body in &mut self.bodies {
                if body.is_kinematic || body.inv_mass <= 0.0 {
                    continue;
                }
                let lv = (body.position - body.prev_position) / h;
                if lv.is_finite() {
                    body.linear_velocity = lv;
                }
                let dq = body.orientation * body.prev_orientation.conjugate();
                let (axis, angle) = dq.to_axis_angle();
                let signed_angle = if angle > std::f32::consts::PI {
                    angle - std::f32::consts::TAU
                } else {
                    angle
                };
                let av = axis * (signed_angle / h);
                if av.is_finite() {
                    body.angular_velocity = av;
                }
            }
            self.prev_step_dt = h;
        }

        self.csr_cache = csr;
        self.step_scratch = scratch;
        report
    }

    fn prepare_substep_warm_start(&mut self) {
        let use_warm = self.config.warm_start == AvbdWarmStartMode::AdaptiveDual;
        let d_decay = if use_warm {
            self.config.dual_warm_decay.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let k_decay = if use_warm {
            self.config.penalty_warm_decay.clamp(0.1, 1.0)
        } else {
            0.0
        };

        for c in &mut self.distance_constraints {
            c.lambda *= d_decay;
            if c.stiffness.is_hard() {
                c.penalty = if use_warm {
                    (c.penalty * k_decay).max(self.config.min_penalty)
                } else {
                    self.config.initial_penalty
                };
            }
            c.prev_residual = f32::INFINITY;
        }
        for p in &mut self.pin_constraints {
            p.lambda *= d_decay;
            if p.stiffness.is_hard() {
                p.penalty = if use_warm {
                    (p.penalty * k_decay).max(self.config.min_penalty)
                } else {
                    self.config.initial_penalty
                };
            }
            p.prev_residual = f32::INFINITY;
        }
        for a in &mut self.rigid_attachments {
            a.lambda *= d_decay;
            if a.stiffness.is_hard() {
                a.penalty = if use_warm {
                    (a.penalty * k_decay).max(self.config.min_penalty)
                } else {
                    self.config.initial_penalty
                };
            }
            a.prev_residual = f32::INFINITY;
        }
        for j in &mut self.rigid_joints {
            j.lambda_pos *= d_decay;
            j.lambda_ang *= d_decay;
            if j.stiffness.is_hard() {
                let floor_p = self.config.min_penalty;
                j.penalty_pos = if use_warm {
                    (j.penalty_pos * k_decay).max(floor_p)
                } else {
                    self.config.initial_penalty
                };
                j.penalty_ang = if use_warm {
                    (j.penalty_ang * k_decay).max(floor_p)
                } else {
                    self.config.initial_penalty
                };
            }
            j.prev_pos_residual = f32::INFINITY;
            j.prev_ang_residual = f32::INFINITY;
        }
        for tet in &mut self.tet_muscles {
            tet.lambda_vol *= d_decay;
            if tet.lambda_lame.is_none() {
                let base_kp = (tet.mu * 4.0).max(self.config.min_penalty);
                tet.penalty_vol = if use_warm {
                    (tet.penalty_vol * k_decay).max(base_kp)
                } else {
                    base_kp.max(self.config.initial_penalty)
                };
            }
        }
    }

    #[inline]
    fn body_world_aabb(body: &AvbdRigidBody) -> Option<(DVec3, DVec3)> {
        if !body.position.is_finite()
            || !body.orientation.is_finite()
            || (body.orientation.length_squared() - 1.0).abs() > 1.0e-3
        {
            return None;
        }
        let he = match body.collider {
            AvbdRigidCollider::None => return None,
            AvbdRigidCollider::Sphere { radius } => {
                if !radius.is_finite() {
                    return None;
                }
                DVec3::splat(f64::from(radius.max(0.0)))
            }
            AvbdRigidCollider::Box { half_extents } => {
                if !half_extents.is_finite() {
                    return None;
                }
                let h = half_extents.max(Vec3::ZERO).as_dvec3();
                let q = body.orientation.as_dquat();
                let ax = q * DVec3::X;
                let ay = q * DVec3::Y;
                let az = q * DVec3::Z;
                ax.abs() * h.x + ay.abs() * h.y + az.abs() * h.z
            }
            AvbdRigidCollider::CapsuleY {
                half_height,
                radius,
            } => {
                if !half_height.is_finite() || !radius.is_finite() {
                    return None;
                }
                let hh = f64::from(half_height.max(0.0));
                let r = f64::from(radius.max(0.0));
                let ay = body.orientation.as_dquat() * DVec3::Y;
                ay.abs() * hh + DVec3::splat(r)
            }
        };
        let pos = body.position.as_dvec3();
        let min = pos - he;
        let max = pos + he;
        if min.is_finite() && max.is_finite() {
            Some((min, max))
        } else {
            None
        }
    }

    #[inline]
    fn node_world_aabb(node: &AvbdNode) -> Option<(DVec3, DVec3)> {
        if !node.position.is_finite() || !node.radius.is_finite() {
            return None;
        }
        let pos = node.position.as_dvec3();
        let r = DVec3::splat(f64::from(node.radius.max(0.0)));
        let min = pos - r;
        let max = pos + r;
        if min.is_finite() && max.is_finite() {
            Some((min, max))
        } else {
            None
        }
    }

    fn generate_contacts_into(&self, scratch: &mut AvbdStepScratch) {
        // Covers both 0.03 sphere/node margin and local Chebyshev 0.025 on rotated 3D boxes
        // (0.025 * sqrt(3) ~= 0.0433013) in f64 so large-coordinate f32 ULPs never drop contacts.
        const BROADPHASE_MARGIN: f64 = 0.046;
        scratch.contacts.clear();
        let init_kp = self.config.initial_penalty.max(25_000.0);

        // 1. Node vs global floor
        if let Some(fy) = self.config.floor_y {
            for (ni, node) in self.nodes.iter().enumerate() {
                if node.is_pinned() {
                    continue;
                }
                let margin = node.radius;
                if node.position.y - margin < fy + 0.02 || scratch.y_nodes[ni].y - margin < fy + 0.02
                {
                    scratch.contacts.push(AvbdContactConstraint {
                        kind: AvbdContactKind::NodePlane {
                            node: ni,
                            plane_y: fy,
                        },
                        normal: Vec3::Y,
                        friction: node.friction.max(0.0).min(self.config.floor_friction),
                        lambda_n: 0.0,
                        penalty_n: init_kp,
                        lambda_t: Vec3::ZERO,
                        penalty_t: init_kp,
                    });
                }
            }
        }

        // 2. Node vs inclined static planes
        if !self.static_planes.is_empty() {
            for (ni, node) in self.nodes.iter().enumerate() {
                if node.is_pinned() {
                    continue;
                }
                for sp in &self.static_planes {
                    let d_cur = (node.position - sp.point).dot(sp.normal) - node.radius;
                    let d_pred = (scratch.y_nodes[ni] - sp.point).dot(sp.normal) - node.radius;
                    if d_cur < 0.02 || d_pred < 0.02 {
                        scratch.contacts.push(AvbdContactConstraint {
                            kind: AvbdContactKind::NodeInclinedPlane {
                                node: ni,
                                plane_point: sp.point,
                                plane_normal: sp.normal,
                            },
                            normal: sp.normal,
                            friction: sp.friction.min(node.friction).max(0.0),
                            lambda_n: 0.0,
                            penalty_n: init_kp,
                            lambda_t: Vec3::ZERO,
                            penalty_t: init_kp,
                        });
                    }
                }
            }
        }

        // Build reusable 1D X-axis SAP AABB lists for finite bodies (used by both Node-Rigid & Rigid-Rigid).
        scratch.sap_bodies.clear();
        scratch.nonfinite_bodies.clear();
        for (bi, body) in self.bodies.iter().enumerate() {
            if matches!(body.collider, AvbdRigidCollider::None) {
                continue;
            }
            if let Some((min, max)) = Self::body_world_aabb(body) {
                scratch.sap_bodies.push(SapAabbEntry {
                    min_x: min.x,
                    max_x: max.x,
                    min_y: min.y,
                    max_y: max.y,
                    min_z: min.z,
                    max_z: max.z,
                    idx: bi,
                });
            } else {
                scratch.nonfinite_bodies.push(bi);
            }
        }
        scratch.sap_bodies.sort_unstable_by(|a, b| {
            a.min_x.total_cmp(&b.min_x).then_with(|| a.idx.cmp(&b.idx))
        });

        // 3. Node vs rigid colliders via 1D X-axis SAP broadphase
        if !self.nodes.is_empty()
            && (!scratch.sap_bodies.is_empty() || !scratch.nonfinite_bodies.is_empty())
        {
            scratch.sap_nodes.clear();
            scratch.nonfinite_nodes.clear();
            for (ni, node) in self.nodes.iter().enumerate() {
                if node.is_pinned() {
                    continue;
                }
                if let Some((min, max)) = Self::node_world_aabb(node) {
                    scratch.sap_nodes.push(SapAabbEntry {
                        min_x: min.x,
                        max_x: max.x,
                        min_y: min.y,
                        max_y: max.y,
                        min_z: min.z,
                        max_z: max.z,
                        idx: ni,
                    });
                } else {
                    scratch.nonfinite_nodes.push(ni);
                }
            }
            scratch.sap_nodes.sort_unstable_by(|a, b| {
                a.min_x.total_cmp(&b.min_x).then_with(|| a.idx.cmp(&b.idx))
            });

            scratch.candidate_pairs.clear();
            // Pass A: body.min_x <= node.min_x <= body.max_x + BROADPHASE_MARGIN
            let mut n_start = 0_usize;
            for b in &scratch.sap_bodies {
                while n_start < scratch.sap_nodes.len()
                    && scratch.sap_nodes[n_start].min_x < b.min_x
                {
                    n_start += 1;
                }
                let limit_x = b.max_x + BROADPHASE_MARGIN;
                for n in &scratch.sap_nodes[n_start..] {
                    if n.min_x > limit_x {
                        break;
                    }
                    if n.max_y + BROADPHASE_MARGIN >= b.min_y
                        && b.max_y + BROADPHASE_MARGIN >= n.min_y
                        && n.max_z + BROADPHASE_MARGIN >= b.min_z
                        && b.max_z + BROADPHASE_MARGIN >= n.min_z
                    {
                        scratch.candidate_pairs.push((n.idx, b.idx));
                    }
                }
            }
            // Pass B: node.min_x < body.min_x <= node.max_x + BROADPHASE_MARGIN
            let mut b_start = 0_usize;
            for n in &scratch.sap_nodes {
                while b_start < scratch.sap_bodies.len()
                    && scratch.sap_bodies[b_start].min_x <= n.min_x
                {
                    b_start += 1;
                }
                let limit_x = n.max_x + BROADPHASE_MARGIN;
                for b in &scratch.sap_bodies[b_start..] {
                    if b.min_x > limit_x {
                        break;
                    }
                    if n.max_y + BROADPHASE_MARGIN >= b.min_y
                        && b.max_y + BROADPHASE_MARGIN >= n.min_y
                        && n.max_z + BROADPHASE_MARGIN >= b.min_z
                        && b.max_z + BROADPHASE_MARGIN >= n.min_z
                    {
                        scratch.candidate_pairs.push((n.idx, b.idx));
                    }
                }
            }
            // Non-finite AABB fallback (zero cost when all AABBs are finite).
            if !scratch.nonfinite_nodes.is_empty() || !scratch.nonfinite_bodies.is_empty() {
                for &ni in &scratch.nonfinite_nodes {
                    for b in &scratch.sap_bodies {
                        scratch.candidate_pairs.push((ni, b.idx));
                    }
                    for &bi in &scratch.nonfinite_bodies {
                        scratch.candidate_pairs.push((ni, bi));
                    }
                }
                for &bi in &scratch.nonfinite_bodies {
                    for n in &scratch.sap_nodes {
                        scratch.candidate_pairs.push((n.idx, bi));
                    }
                }
            }

            scratch.candidate_pairs.sort_unstable();
            for &(ni, bi) in &scratch.candidate_pairs {
                let node = &self.nodes[ni];
                let body = &self.bodies[bi];
                let (n, sd) =
                    body.collider
                        .eval_sdf(body.position, body.orientation, node.position);
                if sd - node.radius < 0.03 {
                    let contact_world = node.position - n * sd;
                    let local_anchor =
                        body.orientation.conjugate() * (contact_world - body.position);
                    scratch.contacts.push(AvbdContactConstraint {
                        kind: AvbdContactKind::NodeRigid {
                            node: ni,
                            body: bi,
                            local_anchor,
                        },
                        normal: n,
                        friction: node.friction.max(body.friction),
                        lambda_n: 0.0,
                        penalty_n: init_kp,
                        lambda_t: Vec3::ZERO,
                        penalty_t: init_kp,
                    });
                }
            }
        }

        // 4. Rigid bodies vs global floor & static planes
        for (bi, body) in self.bodies.iter().enumerate() {
            if body.is_kinematic || body.inv_mass <= 0.0 {
                continue;
            }
            let (corners_arr, corners_len) = body.collider.support_corners_array();
            let corners = &corners_arr[..corners_len];
            if let Some(fy) = self.config.floor_y {
                for &lp in corners {
                    let wp = body.world_point(lp);
                    let yp = scratch.y_body_pos[bi] + body.orientation * lp;
                    if wp.y < fy + 0.03 || yp.y < fy + 0.03 {
                        scratch.contacts.push(AvbdContactConstraint {
                            kind: AvbdContactKind::RigidPlane {
                                body: bi,
                                local_point: lp,
                                plane_point: Vec3::new(wp.x, fy, wp.z),
                                plane_normal: Vec3::Y,
                            },
                            normal: Vec3::Y,
                            friction: body.friction.min(self.config.floor_friction),
                            lambda_n: 0.0,
                            penalty_n: init_kp,
                            lambda_t: Vec3::ZERO,
                            penalty_t: init_kp,
                        });
                    }
                }
            }
            for sp in &self.static_planes {
                for &lp in corners {
                    let wp = body.world_point(lp);
                    let yp = scratch.y_body_pos[bi] + body.orientation * lp;
                    let d_cur = (wp - sp.point).dot(sp.normal);
                    let d_pred = (yp - sp.point).dot(sp.normal);
                    if d_cur < 0.03 || d_pred < 0.03 {
                        scratch.contacts.push(AvbdContactConstraint {
                            kind: AvbdContactKind::RigidPlane {
                                body: bi,
                                local_point: lp,
                                plane_point: sp.point,
                                plane_normal: sp.normal,
                            },
                            normal: sp.normal,
                            friction: body.friction.min(sp.friction),
                            lambda_n: 0.0,
                            penalty_n: init_kp,
                            lambda_t: Vec3::ZERO,
                            penalty_t: init_kp,
                        });
                    }
                }
            }
        }

        // 5. Rigid vs Rigid stacking contacts via 1D X-axis SAP broadphase
        if scratch.sap_bodies.len() + scratch.nonfinite_bodies.len() >= 2 {
            scratch.candidate_pairs.clear();
            for i in 0..scratch.sap_bodies.len() {
                let a = scratch.sap_bodies[i];
                let limit_x = a.max_x + BROADPHASE_MARGIN;
                for &b in &scratch.sap_bodies[(i + 1)..] {
                    if b.min_x > limit_x {
                        break;
                    }
                    if a.max_y + BROADPHASE_MARGIN >= b.min_y
                        && b.max_y + BROADPHASE_MARGIN >= a.min_y
                        && a.max_z + BROADPHASE_MARGIN >= b.min_z
                        && b.max_z + BROADPHASE_MARGIN >= a.min_z
                    {
                        let (bi, bj) = if a.idx < b.idx {
                            (a.idx, b.idx)
                        } else {
                            (b.idx, a.idx)
                        };
                        if !(self.bodies[bi].is_kinematic && self.bodies[bj].is_kinematic) {
                            scratch.candidate_pairs.push((bi, bj));
                        }
                    }
                }
            }
            if !scratch.nonfinite_bodies.is_empty() {
                for (p, &nf_a) in scratch.nonfinite_bodies.iter().enumerate() {
                    for &b in &scratch.sap_bodies {
                        let (bi, bj) = if nf_a < b.idx {
                            (nf_a, b.idx)
                        } else {
                            (b.idx, nf_a)
                        };
                        if !(self.bodies[bi].is_kinematic && self.bodies[bj].is_kinematic) {
                            scratch.candidate_pairs.push((bi, bj));
                        }
                    }
                    for &nf_b in &scratch.nonfinite_bodies[(p + 1)..] {
                        let (bi, bj) = if nf_a < nf_b {
                            (nf_a, nf_b)
                        } else {
                            (nf_b, nf_a)
                        };
                        if !(self.bodies[bi].is_kinematic && self.bodies[bj].is_kinematic) {
                            scratch.candidate_pairs.push((bi, bj));
                        }
                    }
                }
            }

            scratch.candidate_pairs.sort_unstable();
            for &(bi, bj) in &scratch.candidate_pairs {
                let a = &self.bodies[bi];
                let b = &self.bodies[bj];
                let mu_f = 0.5 * (a.friction + b.friction);
                match (a.collider, b.collider) {
                    (
                        AvbdRigidCollider::Sphere { radius: ra },
                        AvbdRigidCollider::Sphere { radius: rb },
                    ) => {
                        let d = a.position - b.position;
                        let dist = d.length();
                        let sum_r = ra + rb;
                        if dist < sum_r + 0.03 {
                            let n = if dist > 1.0e-6 { d / dist } else { Vec3::Y };
                            let la = a.orientation.conjugate() * (-n * ra);
                            let lb = b.orientation.conjugate() * (n * rb);
                            scratch.contacts.push(AvbdContactConstraint {
                                kind: AvbdContactKind::RigidRigid {
                                    body_a: bi,
                                    body_b: bj,
                                    local_point_a: la,
                                    local_point_b: lb,
                                },
                                normal: n,
                                friction: mu_f,
                                lambda_n: 0.0,
                                penalty_n: init_kp,
                                lambda_t: Vec3::ZERO,
                                penalty_t: init_kp,
                            });
                        }
                    }
                    (
                        AvbdRigidCollider::Box { half_extents: he_a },
                        AvbdRigidCollider::Box { half_extents: he_b },
                    ) => {
                        append_box_box_contacts(
                            bi,
                            bj,
                            a,
                            b,
                            he_a,
                            he_b,
                            mu_f,
                            init_kp,
                            &mut scratch.contacts,
                        );
                    }
                    _ => {
                        // Support-corner SDF manifold (both directions: A corners vs B, B corners vs A)
                        let (corners_a, len_a) = a.collider.support_corners_array();
                        for &lp_a in &corners_a[..len_a] {
                            let wp_a = a.world_point(lp_a);
                            let (n_b, sd) = b.collider.eval_sdf(b.position, b.orientation, wp_a);
                            if sd < 0.025 {
                                let wp_b = wp_a - n_b * sd;
                                let lp_b = b.orientation.conjugate() * (wp_b - b.position);
                                scratch.contacts.push(AvbdContactConstraint {
                                    kind: AvbdContactKind::RigidRigid {
                                        body_a: bi,
                                        body_b: bj,
                                        local_point_a: lp_a,
                                        local_point_b: lp_b,
                                    },
                                    normal: n_b,
                                    friction: mu_f,
                                    lambda_n: 0.0,
                                    penalty_n: init_kp,
                                    lambda_t: Vec3::ZERO,
                                    penalty_t: init_kp,
                                });
                            }
                        }
                        let (corners_b, len_b) = b.collider.support_corners_array();
                        for &lp_b in &corners_b[..len_b] {
                            let wp_b = b.world_point(lp_b);
                            let (n_a, sd) = a.collider.eval_sdf(a.position, a.orientation, wp_b);
                            if sd < 0.025 {
                                let wp_a = wp_b - n_a * sd;
                                let lp_a = a.orientation.conjugate() * (wp_a - a.position);
                                scratch.contacts.push(AvbdContactConstraint {
                                    kind: AvbdContactKind::RigidRigid {
                                        body_a: bi,
                                        body_b: bj,
                                        local_point_a: lp_a,
                                        local_point_b: lp_b,
                                    },
                                    // normal points from B -> A (-n_a)
                                    normal: -n_a,
                                    friction: mu_f,
                                    lambda_n: 0.0,
                                    penalty_n: init_kp,
                                    lambda_t: Vec3::ZERO,
                                    penalty_t: init_kp,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_node_block_3x3(
        &mut self,
        i: usize,
        y_i: Vec3,
        inv_h2: f64,
        dist_indices: &[usize],
        pin_indices: &[usize],
        attach_indices: &[usize],
        tet_indices: &[(usize, usize)],
        contact_indices: &[usize],
        contacts: &[AvbdContactConstraint],
    ) {
        let node = self.nodes[i];
        let x_i = node.position.as_dvec3();
        let m_inv_h2 = f64::from(node.mass) * inv_h2;

        let mut g = m_inv_h2 * (x_i - y_i.as_dvec3());
        let mut h_mat = DMat3::from_diagonal(DVec3::splat(m_inv_h2));

        // 1. Distance constraints
        for &ci in dist_indices {
            let c = &self.distance_constraints[ci];
            let (other_idx, sign) = if c.a == i {
                (c.b, 1.0_f64)
            } else {
                (c.a, -1.0_f64)
            };
            let delta = (self.nodes[c.a].position - self.nodes[c.b].position).as_dvec3();
            let len = delta.length();
            if len <= 1.0e-9 {
                continue;
            }
            let dir = (delta / len) * sign;
            let err = len - f64::from(c.rest_length);
            if c.unilateral_max && err <= 0.0 && c.lambda <= 0.0 {
                continue;
            }
            let _ = other_idx;
            let kp = if c.stiffness.is_hard() {
                f64::from(c.penalty)
            } else {
                f64::from(c.stiffness.as_finite_or(0.0))
            };
            let lam = if c.stiffness.is_hard() {
                f64::from(c.lambda)
            } else {
                0.0
            };
            let f_scalar = lam + kp * err;
            g += dir * f_scalar;

            // PSD Gauss-Newton + clamped geometric Hessian: kp * n n^T + max(0, f/len) * (I - n n^T)
            let nn = outer_dvec3(dir, dir);
            let geom = (f_scalar / len).max(0.0);
            h_mat += nn * kp + (DMat3::IDENTITY - nn) * geom;
        }

        // 2. Pin / kinematic bone anchors
        for &pi in pin_indices {
            let p = &self.pin_constraints[pi];
            let err = x_i - p.target.as_dvec3();
            let kp = if p.stiffness.is_hard() {
                f64::from(p.penalty)
            } else {
                f64::from(p.stiffness.as_finite_or(0.0))
            };
            let lam = if p.stiffness.is_hard() {
                p.lambda.as_dvec3()
            } else {
                DVec3::ZERO
            };
            g += lam + kp * err;
            h_mat += DMat3::from_diagonal(DVec3::splat(kp));
        }

        // 3. Two-way rigid-body attachments
        for &ai in attach_indices {
            let att = &self.rigid_attachments[ai];
            let target_w = self.bodies[att.body]
                .world_point(att.local_anchor)
                .as_dvec3();
            let err = x_i - target_w;
            let kp = if att.stiffness.is_hard() {
                f64::from(att.penalty)
            } else {
                f64::from(att.stiffness.as_finite_or(0.0))
            };
            let lam = if att.stiffness.is_hard() {
                att.lambda.as_dvec3()
            } else {
                DVec3::ZERO
            };
            g += lam + kp * err;
            h_mat += DMat3::from_diagonal(DVec3::splat(kp));
        }

        // 4. OTiS-style volume-preserving Neo-Hookean + active muscle fiber tetrahedra
        for &(ti, corner) in tet_indices {
            let tet = &self.tet_muscles[ti];
            let (g_tet, h_tet) = eval_tet_muscle_corner_grad_hess(tet, &self.nodes, corner);
            g += g_tet;
            h_mat += h_tet;
        }

        // 5. Frictional contacts (Augmented Lagrangian normal + Coulomb stick-slip friction)
        let x_prev = node.prev_position.as_dvec3();
        for &ci in contact_indices {
            let ct = &contacts[ci];
            let n = ct.normal.as_dvec3();
            let (gap, surf_prev, surf_curr) = match ct.kind {
                AvbdContactKind::NodePlane { plane_y, .. } => {
                    let g_n = x_i.y - f64::from(node.radius) - f64::from(plane_y);
                    (g_n, DVec3::ZERO, DVec3::ZERO)
                }
                AvbdContactKind::NodeInclinedPlane {
                    plane_point,
                    plane_normal,
                    ..
                } => {
                    let pn = plane_normal.as_dvec3();
                    let g_n = (x_i - plane_point.as_dvec3()).dot(pn) - f64::from(node.radius);
                    (g_n, DVec3::ZERO, DVec3::ZERO)
                }
                AvbdContactKind::NodeRigid {
                    body, local_anchor, ..
                } => {
                    let b = &self.bodies[body];
                    let wp_curr = b.world_point(local_anchor).as_dvec3();
                    let wp_prev = (b.prev_position + b.prev_orientation * local_anchor).as_dvec3();
                    let g_n = (x_i - wp_curr).dot(n) - f64::from(node.radius);
                    (g_n, wp_prev, wp_curr)
                }
                _ => continue,
            };

            let kp_n = f64::from(ct.penalty_n);
            let trial_n = f64::from(ct.lambda_n) + kp_n * gap;
            if trial_n < 0.0 {
                // Active contact (normal force pushes outward along +n)
                g += n * trial_n;
                h_mat += outer_dvec3(n, n) * kp_n;

                if ct.friction > 0.0 {
                    let rel_disp = (x_i - x_prev) - (surf_curr - surf_prev);
                    let u_t = rel_disp - n * rel_disp.dot(n);
                    let limit = f64::from(ct.friction) * (-trial_n);
                    let kp_t = f64::from(ct.penalty_t);
                    let f_t_trial = ct.lambda_t.as_dvec3() + kp_t * u_t;
                    let f_t_mag = f_t_trial.length();
                    let t_proj = DMat3::IDENTITY - outer_dvec3(n, n);
                    if f_t_mag <= limit || f_t_mag <= 1.0e-12 {
                        // Stick regime
                        g += f_t_trial;
                        h_mat += t_proj * kp_t;
                    } else {
                        // Slip regime on Coulomb cone boundary
                        let t_dir = f_t_trial / f_t_mag;
                        g += t_dir * limit;
                        let slip_stiff = (limit / f_t_mag) * kp_t;
                        let perp_proj = t_proj - outer_dvec3(t_dir, t_dir);
                        h_mat += perp_proj * slip_stiff.max(0.0);
                    }
                }
            }
        }

        if let Some(dx) = solve_spd_3x3(h_mat, -g) {
            let max_step = 0.5_f64;
            let len = dx.length();
            let clamped_dx = if len > max_step {
                dx * (max_step / len)
            } else {
                dx
            };
            if clamped_dx.is_finite() {
                self.nodes[i].position = (x_i + clamped_dx).as_vec3();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_rigid_block_6x6(
        &mut self,
        bi: usize,
        y_pos: Vec3,
        y_rot: Quat,
        inv_h2: f64,
        attach_indices: &[usize],
        joint_indices: &[usize],
        contact_indices: &[usize],
        contacts: &[AvbdContactConstraint],
    ) {
        let body = self.bodies[bi];
        let p_cur = body.position.as_dvec3();
        let q_cur = body.orientation;
        let m_inv_h2 = f64::from(body.mass) * inv_h2;
        let i_w = body.world_inertia_dmat3() * inv_h2;

        // Inertial gradient: [m/h^2 (p - y_p); I_w/h^2 * rot_diff(q, y_q)]
        let mut grad = [0.0_f64; 6];
        let gp_inert = m_inv_h2 * (p_cur - y_pos.as_dvec3());
        let ang_err = quat_error_dvec3(q_cur, y_rot);
        let ga_inert = i_w * ang_err;
        grad[0] = gp_inert.x;
        grad[1] = gp_inert.y;
        grad[2] = gp_inert.z;
        grad[3] = ga_inert.x;
        grad[4] = ga_inert.y;
        grad[5] = ga_inert.z;

        let mut hess = [[0.0_f64; 6]; 6];
        hess[0][0] = m_inv_h2;
        hess[1][1] = m_inv_h2;
        hess[2][2] = m_inv_h2;
        add_3x3_block(&mut hess, 3, 3, i_w);

        // 1. Two-way vertex-to-rigid attachments
        for &ai in attach_indices {
            let att = &self.rigid_attachments[ai];
            let r = (q_cur * att.local_anchor).as_dvec3();
            let wp = p_cur + r;
            let node_p = self.nodes[att.node].position.as_dvec3();
            // Energy = 0.5 * kp * ||wp - node_p||^2 - lambda . (node_p - wp)
            let err = wp - node_p;
            let kp = if att.stiffness.is_hard() {
                f64::from(att.penalty)
            } else {
                f64::from(att.stiffness.as_finite_or(0.0))
            };
            let lam = if att.stiffness.is_hard() {
                -att.lambda.as_dvec3()
            } else {
                DVec3::ZERO
            };
            let f_force = lam + kp * err;
            accumulate_point_wrench_6x6(
                &mut grad,
                &mut hess,
                r,
                f_force,
                DMat3::from_diagonal(DVec3::splat(kp)),
            );
        }

        // 2. Rigid-rigid joints (ball-socket + optional angular cone limit)
        for &ji in joint_indices {
            let j = &self.rigid_joints[ji];
            let (is_a, other_idx, local_self, local_other, axis_self, axis_other) =
                if j.body_a == bi {
                    (
                        true,
                        j.body_b,
                        j.local_anchor_a,
                        j.local_anchor_b,
                        j.axis_local_a,
                        j.axis_local_b,
                    )
                } else {
                    (
                        false,
                        j.body_a,
                        j.local_anchor_b,
                        j.local_anchor_a,
                        j.axis_local_b,
                        j.axis_local_a,
                    )
                };
            let sign = if is_a { 1.0_f64 } else { -1.0_f64 };
            let r = (q_cur * local_self).as_dvec3();
            let wp_self = p_cur + r;
            let wp_other = self.bodies[other_idx].world_point(local_other).as_dvec3();
            let err = wp_self - wp_other;
            let kp = if j.stiffness.is_hard() {
                f64::from(j.penalty_pos)
            } else {
                f64::from(j.stiffness.as_finite_or(0.0))
            };
            let lam = if j.stiffness.is_hard() {
                j.lambda_pos.as_dvec3() * sign
            } else {
                DVec3::ZERO
            };
            let f_force = lam + kp * err;
            accumulate_point_wrench_6x6(
                &mut grad,
                &mut hess,
                r,
                f_force,
                DMat3::from_diagonal(DVec3::splat(kp)),
            );

            if let Some(max_cone) = j.max_cone_angle_rad {
                let a_w = (q_cur * axis_self).normalize_or(Vec3::Y).as_dvec3();
                let b_w = (self.bodies[other_idx].orientation * axis_other)
                    .normalize_or(Vec3::Y)
                    .as_dvec3();
                let cos_a = a_w.dot(b_w).clamp(-1.0, 1.0);
                let angle = cos_a.acos();
                if angle > f64::from(max_cone) {
                    let excess = angle - f64::from(max_cone);
                    let axis = a_w.cross(b_w);
                    let axis_len = axis.length();
                    if axis_len > 1.0e-7 {
                        let u = axis / axis_len;
                        // To align a_w toward b_w, rotate self by +excess * u -> energy gradient is -kp * excess * u
                        let kp_a = if j.stiffness.is_hard() {
                            f64::from(j.penalty_ang)
                        } else {
                            f64::from(j.stiffness.as_finite_or(0.0))
                        };
                        let lam_a = if j.stiffness.is_hard() {
                            j.lambda_ang.as_dvec3() * sign
                        } else {
                            DVec3::ZERO
                        };
                        let tau = lam_a - u * (kp_a * excess);
                        grad[3] += tau.x;
                        grad[4] += tau.y;
                        grad[5] += tau.z;
                        add_3x3_block(&mut hess, 3, 3, outer_dvec3(u, u) * kp_a);
                    }
                }
            }
        }

        // 3. Frictional contacts on rigid body
        for &ci in contact_indices {
            let ct = &contacts[ci];
            let n = ct.normal.as_dvec3();
            let (r, gap, rel_disp_pt) = match ct.kind {
                AvbdContactKind::NodeRigid {
                    node, local_anchor, ..
                } => {
                    let r = (q_cur * local_anchor).as_dvec3();
                    let wp = p_cur + r;
                    let np = self.nodes[node].position.as_dvec3();
                    let np_prev = self.nodes[node].prev_position.as_dvec3();
                    let wp_prev =
                        (body.prev_position + body.prev_orientation * local_anchor).as_dvec3();
                    let g_n = (np - wp).dot(n) - f64::from(self.nodes[node].radius);
                    let rel = (wp - wp_prev) - (np - np_prev);
                    // Wait: gap increases if wp moves along -n; so gradient wrt wp is -(trial_n) * n
                    (r, g_n, rel)
                }
                AvbdContactKind::RigidPlane {
                    local_point,
                    plane_point,
                    plane_normal,
                    ..
                } => {
                    let pn = plane_normal.as_dvec3();
                    let r = (q_cur * local_point).as_dvec3();
                    let wp = p_cur + r;
                    let wp_prev =
                        (body.prev_position + body.prev_orientation * local_point).as_dvec3();
                    let g_n = (wp - plane_point.as_dvec3()).dot(pn);
                    let rel = wp - wp_prev;
                    let kp_n = f64::from(ct.penalty_n);
                    let trial_n = f64::from(ct.lambda_n) + kp_n * g_n;
                    if trial_n < 0.0 {
                        let f_n = pn * trial_n;
                        let mut k_mat = outer_dvec3(pn, pn) * kp_n;
                        let mut f_total = f_n;
                        if ct.friction > 0.0 {
                            let u_t = rel - pn * rel.dot(pn);
                            let limit = f64::from(ct.friction) * (-trial_n);
                            let kp_t = f64::from(ct.penalty_t);
                            let f_t_trial = ct.lambda_t.as_dvec3() + kp_t * u_t;
                            let f_t_mag = f_t_trial.length();
                            let t_proj = DMat3::IDENTITY - outer_dvec3(pn, pn);
                            if f_t_mag <= limit || f_t_mag <= 1.0e-12 {
                                f_total += f_t_trial;
                                k_mat += t_proj * kp_t;
                            } else {
                                let t_dir = f_t_trial / f_t_mag;
                                f_total += t_dir * limit;
                                let perp = t_proj - outer_dvec3(t_dir, t_dir);
                                k_mat += perp * ((limit / f_t_mag) * kp_t).max(0.0);
                            }
                        }
                        accumulate_point_wrench_6x6(&mut grad, &mut hess, r, f_total, k_mat);
                    }
                    continue;
                }
                AvbdContactKind::RigidRigid {
                    body_a,
                    body_b,
                    local_point_a,
                    local_point_b,
                } => {
                    let is_a = body_a == bi;
                    let (lp_self, other_idx, lp_other, sign) = if is_a {
                        (local_point_a, body_b, local_point_b, 1.0_f64)
                    } else {
                        (local_point_b, body_a, local_point_a, -1.0_f64)
                    };
                    let r = (q_cur * lp_self).as_dvec3();
                    let wp_self = p_cur + r;
                    let wp_self_prev =
                        (body.prev_position + body.prev_orientation * lp_self).as_dvec3();
                    let other = &self.bodies[other_idx];
                    let wp_other = other.world_point(lp_other).as_dvec3();
                    let wp_other_prev =
                        (other.prev_position + other.prev_orientation * lp_other).as_dvec3();
                    let g_n = if is_a {
                        (wp_self - wp_other).dot(n)
                    } else {
                        (wp_other - wp_self).dot(n)
                    };
                    let kp_n = f64::from(ct.penalty_n);
                    let trial_n = f64::from(ct.lambda_n) + kp_n * g_n;
                    if trial_n < 0.0 {
                        let f_n = n * (trial_n * sign);
                        let mut k_mat = outer_dvec3(n, n) * kp_n;
                        let mut f_total = f_n;
                        if ct.friction > 0.0 {
                            let rel_ab = if is_a {
                                (wp_self - wp_self_prev) - (wp_other - wp_other_prev)
                            } else {
                                (wp_other - wp_other_prev) - (wp_self - wp_self_prev)
                            };
                            let u_t = rel_ab - n * rel_ab.dot(n);
                            let limit = f64::from(ct.friction) * (-trial_n);
                            let kp_t = f64::from(ct.penalty_t);
                            let f_t_trial = ct.lambda_t.as_dvec3() + kp_t * u_t;
                            let f_t_mag = f_t_trial.length();
                            let t_proj = DMat3::IDENTITY - outer_dvec3(n, n);
                            if f_t_mag <= limit || f_t_mag <= 1.0e-12 {
                                f_total += f_t_trial * sign;
                                k_mat += t_proj * kp_t;
                            } else {
                                let t_dir = f_t_trial / f_t_mag;
                                f_total += t_dir * (limit * sign);
                                let perp = t_proj - outer_dvec3(t_dir, t_dir);
                                k_mat += perp * ((limit / f_t_mag) * kp_t).max(0.0);
                            }
                        }
                        accumulate_point_wrench_6x6(&mut grad, &mut hess, r, f_total, k_mat);
                    }
                    continue;
                }
                _ => continue,
            };

            // Handle NodeRigid reaction on the rigid body
            let kp_n = f64::from(ct.penalty_n);
            let trial_n = f64::from(ct.lambda_n) + kp_n * gap;
            if trial_n < 0.0 {
                let mut f_total = -n * trial_n;
                let mut k_mat = outer_dvec3(n, n) * kp_n;
                if ct.friction > 0.0 {
                    let u_t = rel_disp_pt - n * rel_disp_pt.dot(n);
                    let limit = f64::from(ct.friction) * (-trial_n);
                    let kp_t = f64::from(ct.penalty_t);
                    let f_t_trial = -ct.lambda_t.as_dvec3() + kp_t * u_t;
                    let f_t_mag = f_t_trial.length();
                    let t_proj = DMat3::IDENTITY - outer_dvec3(n, n);
                    if f_t_mag <= limit || f_t_mag <= 1.0e-12 {
                        f_total += f_t_trial;
                        k_mat += t_proj * kp_t;
                    } else {
                        let t_dir = f_t_trial / f_t_mag;
                        f_total += t_dir * limit;
                        let perp = t_proj - outer_dvec3(t_dir, t_dir);
                        k_mat += perp * ((limit / f_t_mag) * kp_t).max(0.0);
                    }
                }
                accumulate_point_wrench_6x6(&mut grad, &mut hess, r, f_total, k_mat);
            }
        }

        if let Some(dx6) = solve_ldlt_6x6(hess, grad.map(|x| -x)) {
            let dp = DVec3::new(dx6[0], dx6[1], dx6[2]);
            let dtheta = DVec3::new(dx6[3], dx6[4], dx6[5]);
            let dp_len = dp.length();
            let dp_clamped = if dp_len > 0.5 {
                dp * (0.5 / dp_len)
            } else {
                dp
            };
            let dt_len = dtheta.length();
            let dt_clamped = if dt_len > 0.5 {
                dtheta * (0.5 / dt_len)
            } else {
                dtheta
            };
            if dp_clamped.is_finite() && dt_clamped.is_finite() {
                self.bodies[bi].position = (p_cur + dp_clamped).as_vec3();
                self.bodies[bi].orientation = integrate_rot_dvec3(q_cur, dt_clamped);
            }
        }
    }

    fn update_duals_and_penalties(&mut self, contacts: &mut [AvbdContactConstraint]) -> (f32, f32) {
        let mut max_res = 0.0_f32;
        let mut max_pen = 0.0_f32;
        let beta = self.config.penalty_growth.max(1.0);
        let k_max = self.config.max_penalty;
        let shrink = self.config.residual_shrink_ratio.clamp(0.05, 0.99);

        // 1. Distance constraints
        for c in &mut self.distance_constraints {
            if !c.stiffness.is_hard() {
                continue;
            }
            let len = (self.nodes[c.a].position - self.nodes[c.b].position).length();
            let err = len - c.rest_length;
            let res = if c.unilateral_max {
                err.max(0.0)
            } else {
                err.abs()
            };
            max_res = max_res.max(res);
            c.lambda += c.penalty * err;
            if c.unilateral_max {
                c.lambda = c.lambda.max(0.0);
            }
            if res > 1.0e-5 && res > shrink * c.prev_residual {
                c.penalty = (c.penalty * beta).min(k_max);
            }
            c.prev_residual = res;
            max_pen = max_pen.max(c.penalty);
        }

        // 2. Pin constraints
        for p in &mut self.pin_constraints {
            if !p.stiffness.is_hard() {
                continue;
            }
            let err = self.nodes[p.node].position - p.target;
            let res = err.length();
            max_res = max_res.max(res);
            p.lambda += err * p.penalty;
            if res > 1.0e-5 && res > shrink * p.prev_residual {
                p.penalty = (p.penalty * beta).min(k_max);
            }
            p.prev_residual = res;
            max_pen = max_pen.max(p.penalty);
        }

        // 3. Two-way rigid attachments
        for a in &mut self.rigid_attachments {
            if !a.stiffness.is_hard() {
                continue;
            }
            let wp = self.bodies[a.body].world_point(a.local_anchor);
            let err = self.nodes[a.node].position - wp;
            let res = err.length();
            max_res = max_res.max(res);
            a.lambda += err * a.penalty;
            if res > 1.0e-5 && res > shrink * a.prev_residual {
                a.penalty = (a.penalty * beta).min(k_max);
            }
            a.prev_residual = res;
            max_pen = max_pen.max(a.penalty);
        }

        // 4. Rigid joints
        for j in &mut self.rigid_joints {
            if !j.stiffness.is_hard() {
                continue;
            }
            let wp_a = self.bodies[j.body_a].world_point(j.local_anchor_a);
            let wp_b = self.bodies[j.body_b].world_point(j.local_anchor_b);
            let err = wp_a - wp_b;
            let res = err.length();
            max_res = max_res.max(res);
            j.lambda_pos += err * j.penalty_pos;
            if res > 1.0e-5 && res > shrink * j.prev_pos_residual {
                j.penalty_pos = (j.penalty_pos * beta).min(k_max);
            }
            j.prev_pos_residual = res;
            max_pen = max_pen.max(j.penalty_pos);

            if let Some(max_cone) = j.max_cone_angle_rad {
                let a_w =
                    (self.bodies[j.body_a].orientation * j.axis_local_a).normalize_or(Vec3::Y);
                let b_w =
                    (self.bodies[j.body_b].orientation * j.axis_local_b).normalize_or(Vec3::Y);
                let angle = a_w.dot(b_w).clamp(-1.0, 1.0).acos();
                if angle > max_cone {
                    let excess = angle - max_cone;
                    let axis = a_w.cross(b_w).normalize_or_zero();
                    max_res = max_res.max(excess);
                    j.lambda_ang -= axis * (j.penalty_ang * excess);
                    if excess > 1.0e-4 && excess > shrink * j.prev_ang_residual {
                        j.penalty_ang = (j.penalty_ang * beta).min(k_max);
                    }
                    j.prev_ang_residual = excess;
                } else {
                    j.lambda_ang = Vec3::ZERO;
                    j.prev_ang_residual = 0.0;
                }
                max_pen = max_pen.max(j.penalty_ang);
            }
        }

        // 5. OTiS volume-preserving tet muscles
        for tet in &mut self.tet_muscles {
            if tet.lambda_lame.is_none() {
                let j_det = tet.det_f(&self.nodes);
                let c_vol = j_det - 1.0;
                max_res = max_res.max(c_vol.abs());
                tet.lambda_vol += tet.penalty_vol * c_vol;
                if c_vol.abs() > 1.0e-3 {
                    tet.penalty_vol = (tet.penalty_vol * 1.25).min(k_max);
                }
                max_pen = max_pen.max(tet.penalty_vol);
            }
        }

        // 6. Frictional contacts
        for ct in contacts.iter_mut() {
            let n = ct.normal;
            let (gap, rel_disp) = match ct.kind {
                AvbdContactKind::NodePlane { node, plane_y } => {
                    let nd = &self.nodes[node];
                    (
                        nd.position.y - nd.radius - plane_y,
                        nd.position - nd.prev_position,
                    )
                }
                AvbdContactKind::NodeInclinedPlane {
                    node,
                    plane_point,
                    plane_normal,
                } => {
                    let nd = &self.nodes[node];
                    (
                        (nd.position - plane_point).dot(plane_normal) - nd.radius,
                        nd.position - nd.prev_position,
                    )
                }
                AvbdContactKind::NodeRigid {
                    node,
                    body,
                    local_anchor,
                } => {
                    let nd = &self.nodes[node];
                    let b = &self.bodies[body];
                    let wp = b.world_point(local_anchor);
                    let wp_prev = b.prev_position + b.prev_orientation * local_anchor;
                    (
                        (nd.position - wp).dot(n) - nd.radius,
                        (nd.position - nd.prev_position) - (wp - wp_prev),
                    )
                }
                AvbdContactKind::RigidPlane {
                    body,
                    local_point,
                    plane_point,
                    plane_normal,
                } => {
                    let b = &self.bodies[body];
                    let wp = b.world_point(local_point);
                    let wp_prev = b.prev_position + b.prev_orientation * local_point;
                    ((wp - plane_point).dot(plane_normal), wp - wp_prev)
                }
                AvbdContactKind::RigidRigid {
                    body_a,
                    body_b,
                    local_point_a,
                    local_point_b,
                } => {
                    let a = &self.bodies[body_a];
                    let b = &self.bodies[body_b];
                    let wp_a = a.world_point(local_point_a);
                    let wp_b = b.world_point(local_point_b);
                    let wp_a_prev = a.prev_position + a.prev_orientation * local_point_a;
                    let wp_b_prev = b.prev_position + b.prev_orientation * local_point_b;
                    (
                        (wp_a - wp_b).dot(n),
                        (wp_a - wp_a_prev) - (wp_b - wp_b_prev),
                    )
                }
            };

            let trial_n = ct.lambda_n + ct.penalty_n * gap;
            if trial_n < 0.0 {
                ct.lambda_n = trial_n;
                max_res = max_res.max((-gap).max(0.0));
                if (-gap) > 1.0e-4 {
                    ct.penalty_n = (ct.penalty_n * 1.5).min(k_max);
                }
                let u_t = rel_disp - n * rel_disp.dot(n);
                let limit = ct.friction * (-ct.lambda_n);
                let f_t = ct.lambda_t + u_t * ct.penalty_t;
                let mag = f_t.length();
                ct.lambda_t = if mag > limit && mag > 1.0e-8 {
                    f_t * (limit / mag)
                } else {
                    f_t
                };
            } else {
                ct.lambda_n = 0.0;
                ct.lambda_t = Vec3::ZERO;
            }
            max_pen = max_pen.max(ct.penalty_n);
        }

        (max_res, max_pen)
    }
}

// ============================================================================
// Math & Element Helpers (3x3 / 6x6 LDLT + OTiS Muscle Neo-Hookean)
// ============================================================================

#[inline]
fn outer_dvec3(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

#[inline]
fn integrate_rot_dvec3(q: Quat, dtheta: DVec3) -> Quat {
    let angle = dtheta.length();
    if angle < 1.0e-12 || !angle.is_finite() {
        return q.normalize();
    }
    let axis = (dtheta / angle).as_vec3();
    (Quat::from_axis_angle(axis, angle as f32) * q).normalize()
}

#[inline]
fn quat_error_dvec3(q: Quat, target: Quat) -> DVec3 {
    let mut dq = q * target.conjugate();
    if dq.w < 0.0 {
        dq = -dq;
    }
    let (axis, angle) = dq.to_axis_angle();
    (axis * angle).as_dvec3()
}

fn add_3x3_block(dst: &mut [[f64; 6]; 6], r0: usize, c0: usize, m: DMat3) {
    let cols = [m.x_axis, m.y_axis, m.z_axis];
    for c in 0..3 {
        dst[r0][c0 + c] += cols[c].x;
        dst[r0 + 1][c0 + c] += cols[c].y;
        dst[r0 + 2][c0 + c] += cols[c].z;
    }
}

/// Accumulates wrench `f_world` and stiffness `k_mat` at lever arm `r` into 6-DOF block `[grad, hess]`.
/// Displacement of point at `r` under `(dp, dtheta)` is `dp + dtheta x r = dp - [r]_x dtheta`.
fn accumulate_point_wrench_6x6(
    grad: &mut [f64; 6],
    hess: &mut [[f64; 6]; 6],
    r: DVec3,
    f_world: DVec3,
    k_mat: DMat3,
) {
    let tau = r.cross(f_world);
    grad[0] += f_world.x;
    grad[1] += f_world.y;
    grad[2] += f_world.z;
    grad[3] += tau.x;
    grad[4] += tau.y;
    grad[5] += tau.z;

    // Skew matrix [r]_x such that [r]_x v = r x v; Jacobian J = [I, -[r]_x]
    // J^T K J = [K, -K [r]_x; [r]_x K, -[r]_x K [r]_x]
    let r_skew = DMat3::from_cols(
        DVec3::new(0.0, r.z, -r.y),
        DVec3::new(-r.z, 0.0, r.x),
        DVec3::new(r.y, -r.x, 0.0),
    );
    let k_pr = -(k_mat * r_skew);
    let k_rp = k_pr.transpose();
    let k_rr = r_skew.transpose() * k_mat * r_skew;

    add_3x3_block(hess, 0, 0, k_mat);
    add_3x3_block(hess, 0, 3, k_pr);
    add_3x3_block(hess, 3, 0, k_rp);
    add_3x3_block(hess, 3, 3, k_rr);
}

fn solve_spd_3x3(h: DMat3, rhs: DVec3) -> Option<DVec3> {
    // Symmetric LDLT with tiny Tikhonov guard
    let a = [
        [h.x_axis.x + 1.0e-9, h.y_axis.x, h.z_axis.x],
        [h.y_axis.x, h.y_axis.y + 1.0e-9, h.z_axis.y],
        [h.z_axis.x, h.z_axis.y, h.z_axis.z + 1.0e-9],
    ];
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1.0e-18 || !det.is_finite() {
        return Some(DVec3::new(
            rhs.x / a[0][0].max(1.0),
            rhs.y / a[1][1].max(1.0),
            rhs.z / a[2][2].max(1.0),
        ));
    }
    let m = DMat3::from_cols(
        DVec3::new(a[0][0], a[1][0], a[2][0]),
        DVec3::new(a[0][1], a[1][1], a[2][1]),
        DVec3::new(a[0][2], a[1][2], a[2][2]),
    );
    let sol = m.inverse() * rhs;
    if sol.is_finite() { Some(sol) } else { None }
}

fn solve_ldlt_6x6(mut a: [[f64; 6]; 6], b: [f64; 6]) -> Option<[f64; 6]> {
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += 1.0e-9;
    }
    let mut l = [[0.0_f64; 6]; 6];
    let mut d = [0.0_f64; 6];
    for i in 0..6 {
        l[i][i] = 1.0;
        let mut sum_d = a[i][i];
        for k in 0..i {
            sum_d -= l[i][k] * l[i][k] * d[k];
        }
        if !sum_d.is_finite() || sum_d.abs() < 1.0e-14 {
            d[i] = 1.0e-6;
        } else {
            d[i] = sum_d;
        }
        for j in (i + 1)..6 {
            let mut sum = a[j][i];
            for k in 0..i {
                sum -= l[j][k] * l[i][k] * d[k];
            }
            l[j][i] = sum / d[i];
        }
    }

    let mut y = [0.0_f64; 6];
    for i in 0..6 {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum;
    }

    let mut x = [0.0_f64; 6];
    for i in (0..6).rev() {
        let mut sum = y[i] / d[i];
        for k in (i + 1)..6 {
            sum -= l[k][i] * x[k];
        }
        if !sum.is_finite() {
            return None;
        }
        x[i] = sum;
    }
    Some(x)
}

/// Evaluates nodal gradient and $3\times 3$ PSD Hessian for corner `corner` of an OTiS-style
/// volume-preserving Neo-Hookean + active muscle fiber tetrahedron.
fn eval_tet_muscle_corner_grad_hess(
    tet: &AvbdTetMuscleElement,
    nodes: &[AvbdNode],
    corner: usize,
) -> (DVec3, DMat3) {
    let p0 = nodes[tet.indices[0]].position.as_dvec3();
    let p1 = nodes[tet.indices[1]].position.as_dvec3();
    let p2 = nodes[tet.indices[2]].position.as_dvec3();
    let p3 = nodes[tet.indices[3]].position.as_dvec3();
    let ds = DMat3::from_cols(p1 - p0, p2 - p0, p3 - p0);
    let dm_inv = tet.dm_inv.as_dmat3();
    let f = ds * dm_inv;
    let dm_inv_t = dm_inv.transpose();

    // Shape gradient vector w_c for corner in {0, 1, 2, 3}: dF/dx_c = (.) * w_c^T
    let r0 = dm_inv_t.x_axis;
    let r1 = dm_inv_t.y_axis;
    let r2 = dm_inv_t.z_axis;
    let w_c = match corner {
        0 => -(r0 + r1 + r2),
        1 => r0,
        2 => r1,
        _ => r2,
    };

    let vol = f64::from(tet.rest_volume);
    let mu = f64::from(tet.mu);
    let j = f.determinant();

    // Cofactor columns: dJ/dF = cof(F)
    let c0 = f.y_axis.cross(f.z_axis);
    let c1 = f.z_axis.cross(f.x_axis);
    let c2 = f.x_axis.cross(f.y_axis);
    let cof = DMat3::from_cols(c0, c1, c2);

    // 1. Deviatoric Stable Neo-Hookean: 0.5 * mu * (||F||_F^2 - 3)
    //    dPsi/dF_dev = mu * F
    let mut pk1 = mu * f;
    let mut hess = DMat3::from_diagonal(DVec3::splat(vol * mu * w_c.length_squared()));

    // 2. Volumetric term: C_vol = J - 1 (with optional offset for finite Lamé, or J - 1 for AL)
    let (scale_j, kp_vol) = if let Some(lam) = tet.lambda_lame {
        let j_target = 1.0 + mu / f64::from(lam).max(1.0e-6);
        (f64::from(lam) * (j - j_target), f64::from(lam))
    } else {
        // Hard volume preservation via Augmented Lagrangian:
        // E_vol = vol * (lambda_vol * (J - 1) + 0.5 * penalty_vol * (J - 1)^2)
        let kp = f64::from(tet.penalty_vol);
        let lam_v = f64::from(tet.lambda_vol);
        (lam_v + kp * (j - 1.0), kp)
    };
    pk1 += scale_j * cof;

    let g_vol_c = cof * w_c;
    hess += outer_dvec3(g_vol_c, g_vol_c) * (vol * kp_vol);

    // 3. Anisotropic OTiS Muscle Fiber Contraction:
    //    stretch = ||F * a0||, E_fiber = 0.5 * vol * k_fiber * (stretch - stretch_target)^2
    if tet.fiber_stiffness > 0.0 {
        let a0 = tet.fiber_dir_rest.as_dvec3();
        let fa = f * a0;
        let stretch = fa.length();
        let target_stretch =
            1.0 - f64::from(tet.activation.clamp(0.0, 1.0) * tet.max_contraction.clamp(0.0, 0.7));
        if stretch > 1.0e-8 {
            let dir = fa / stretch;
            let k_fib = f64::from(tet.fiber_stiffness);
            let fib_err = stretch - target_stretch;
            let a_dot_w = a0.dot(w_c);
            let pk1_fib = outer_dvec3(dir * (k_fib * fib_err), a0);
            pk1 += pk1_fib;
            hess += outer_dvec3(dir, dir) * (vol * k_fib * a_dot_w * a_dot_w);
        }
    }

    // Inversion recovery guard when J <= 0: add restoring pull toward identity/polar rotation
    if j <= 1.0e-3 {
        let inv_stiff = mu * 2.0;
        let g_rec = (f - DMat3::IDENTITY) * w_c * (vol * inv_stiff);
        let grad_main = (pk1 * w_c) * vol + g_rec;
        hess += DMat3::from_diagonal(DVec3::splat(vol * inv_stiff * w_c.length_squared()));
        return (grad_main, hess);
    }

    let grad = (pk1 * w_c) * vol;
    (grad, hess)
}

#[allow(clippy::too_many_arguments)]
fn append_box_box_contacts(
    bi: usize,
    bj: usize,
    a: &AvbdRigidBody,
    b: &AvbdRigidBody,
    he_a: Vec3,
    he_b: Vec3,
    mu_f: f32,
    init_kp: f32,
    out: &mut Vec<AvbdContactConstraint>,
) {
    let axes_a = [
        (a.orientation * Vec3::X).normalize_or(Vec3::X),
        (a.orientation * Vec3::Y).normalize_or(Vec3::Y),
        (a.orientation * Vec3::Z).normalize_or(Vec3::Z),
    ];
    let axes_b = [
        (b.orientation * Vec3::X).normalize_or(Vec3::X),
        (b.orientation * Vec3::Y).normalize_or(Vec3::Y),
        (b.orientation * Vec3::Z).normalize_or(Vec3::Z),
    ];
    let d_ab = a.position - b.position;
    let margin = 0.025_f32;

    let mut best_pen = f32::INFINITY;
    let mut best_axis = Vec3::Y;

    for axis in axes_a.into_iter().chain(axes_b) {
        let ra = he_a.x * axis.dot(axes_a[0]).abs()
            + he_a.y * axis.dot(axes_a[1]).abs()
            + he_a.z * axis.dot(axes_a[2]).abs();
        let rb = he_b.x * axis.dot(axes_b[0]).abs()
            + he_b.y * axis.dot(axes_b[1]).abs()
            + he_b.z * axis.dot(axes_b[2]).abs();
        let dist = d_ab.dot(axis).abs();
        let pen = (ra + rb) - dist;
        if pen < -margin {
            return;
        }
        if pen < best_pen {
            best_pen = pen;
            best_axis = if d_ab.dot(axis) >= 0.0 { axis } else { -axis };
        }
    }

    // `best_axis` points from B -> A.
    let n = best_axis.normalize_or(Vec3::Y);
    let n_in_b = (b.orientation.conjugate() * n).normalize_or(Vec3::Y);
    let support_b = he_b.x * n_in_b.x.abs() + he_b.y * n_in_b.y.abs() + he_b.z * n_in_b.z.abs();
    let neg_n_in_a = (a.orientation.conjugate() * (-n)).normalize_or(Vec3::Y);
    let support_a =
        he_a.x * neg_n_in_a.x.abs() + he_a.y * neg_n_in_a.y.abs() + he_a.z * neg_n_in_a.z.abs();

    let (corners_a, len_a) = a.collider.support_corners_array();
    for &lp_a in &corners_a[..len_a] {
        let wp_a = a.world_point(lp_a);
        if (wp_a - a.position).dot(-n) <= 0.0 {
            continue;
        }
        let local_in_b = b.orientation.conjugate() * (wp_a - b.position);
        let q = local_in_b.abs() - he_b;
        if q.max_element() < margin {
            let proj = local_in_b + n_in_b * (support_b - local_in_b.dot(n_in_b));
            let lp_b = proj.clamp(-he_b, he_b);
            out.push(AvbdContactConstraint {
                kind: AvbdContactKind::RigidRigid {
                    body_a: bi,
                    body_b: bj,
                    local_point_a: lp_a,
                    local_point_b: lp_b,
                },
                normal: n,
                friction: mu_f,
                lambda_n: 0.0,
                penalty_n: init_kp,
                lambda_t: Vec3::ZERO,
                penalty_t: init_kp,
            });
        }
    }

    let (corners_b, len_b) = b.collider.support_corners_array();
    for &lp_b in &corners_b[..len_b] {
        let wp_b = b.world_point(lp_b);
        if (wp_b - b.position).dot(n) <= 0.0 {
            continue;
        }
        let local_in_a = a.orientation.conjugate() * (wp_b - a.position);
        let q = local_in_a.abs() - he_a;
        if q.max_element() < margin {
            let proj = local_in_a + neg_n_in_a * (support_a - local_in_a.dot(neg_n_in_a));
            let lp_a = proj.clamp(-he_a, he_a);
            out.push(AvbdContactConstraint {
                kind: AvbdContactKind::RigidRigid {
                    body_a: bi,
                    body_b: bj,
                    local_point_a: lp_a,
                    local_point_b: lp_b,
                },
                normal: n,
                friction: mu_f,
                lambda_n: 0.0,
                penalty_n: init_kp,
                lambda_t: Vec3::ZERO,
                penalty_t: init_kp,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_gravity_turns_a_box_and_preserves_the_uniform_baseline() {
        let kernel = GaussianKernel3::new(
            Vec3::ZERO,
            Vec3::new(2.0, 0.7, 1.0),
            Quat::from_rotation_z(0.4),
        )
        .unwrap();
        assert!(GaussianGravityField::new(kernel, -5.0, 1.0).is_none());
        let field = GaussianGravityField::new(kernel, -5.0, 5.0).unwrap();
        let mut world = AvbdWorld::new(AvbdConfig {
            gravity: Vec3::ZERO,
            floor_y: None,
            substeps: 1,
            ..Default::default()
        });
        let body = world.add_body(AvbdRigidBody::dynamic_box(
            Vec3::new(1.4, 0.5, 0.0),
            Vec3::new(0.8, 0.2, 0.2),
            3.0,
        ));
        let mut plain = world.clone();
        let mut explicit_empty = world.clone();
        plain.step(1.0 / 120.0);
        explicit_empty.step_with_gaussian_gravity(1.0 / 120.0, &[]);
        assert_eq!(plain, explicit_empty);
        world.step_with_gaussian_gravity(1.0 / 120.0, &[field]);
        assert!(world.bodies[body].linear_velocity.x < 0.0);
        assert!(world.bodies[body].angular_velocity.z.abs() > 0.001);
    }

    #[test]
    fn gaussian_gravity_energy_error_reduces_at_finer_timestep() {
        let kernel = GaussianKernel3::new(Vec3::ZERO, Vec3::splat(2.0), Quat::IDENTITY).unwrap();
        let field = GaussianGravityField::new(kernel, -4.0, 2.0).unwrap();
        let measure = |steps: u32| {
            let mut world = AvbdWorld::new(AvbdConfig {
                gravity: Vec3::ZERO,
                floor_y: None,
                substeps: 1,
                ..Default::default()
            });
            let mut body = AvbdRigidBody::dynamic_sphere(Vec3::X, 0.1, 1.0);
            body.linear_damping = 0.0;
            body.linear_velocity = Vec3::Z * 0.85;
            let id = world.add_body(body);
            let energy = |body: AvbdRigidBody| {
                let (value, _) = kernel.value_and_gradient(body.position).unwrap();
                0.5 * body.linear_velocity.as_dvec3().length_squared() - 4.0 * value
            };
            let initial_energy = energy(body);
            let mut worst_error: f64 = 0.0;
            for _ in 0..steps {
                world.step_with_gaussian_gravity(2.0 / steps as f32, &[field]);
                worst_error = worst_error.max((energy(world.bodies[id]) - initial_energy).abs());
            }
            worst_error
        };
        let coarse = measure(60);
        let fine = measure(240);
        println!(
            "stationary potential maximum energy error per kg: {coarse:.6} at 30 Hz, {fine:.6} at 120 Hz"
        );
        assert!(fine < coarse * 0.6);
        assert!(fine < 0.02);
    }

    #[test]
    fn deterministic_coloring_and_reproducibility() {
        let build = || {
            let mut w = AvbdWorld::default();
            for i in 0..6 {
                let mut n = AvbdNode::dynamic(Vec3::new(i as f32 * 0.25, 2.0, 0.0), 0.2);
                if i == 0 {
                    n = AvbdNode::pinned(n.position);
                }
                w.add_node(n);
            }
            for i in 0..5 {
                w.add_distance_constraint(AvbdDistanceConstraint::new(
                    i,
                    i + 1,
                    0.25,
                    AvbdStiffness::Infinite,
                ));
            }
            w
        };

        let mut w1 = build();
        let mut w2 = build();
        let c1 = w1.rebuild_deterministic_coloring();
        let c2 = w2.rebuild_deterministic_coloring();
        assert_eq!(c1, c2);
        assert!(c1 >= 2);
        for c in &w1.distance_constraints {
            assert_ne!(w1.nodes[c.a].color, w1.nodes[c.b].color);
        }

        for _ in 0..30 {
            w1.step(1.0 / 60.0);
            w2.step(1.0 / 60.0);
        }
        assert_eq!(w1.state_digest(), w2.state_digest());
    }

    #[test]
    fn infinite_stiffness_pin_and_pendulum_zero_compliance_drift() {
        let mut w = AvbdWorld::new(AvbdConfig {
            substeps: 2,
            primal_iterations: 8,
            dual_iterations: 6,
            floor_y: None,
            ..AvbdConfig::default()
        });
        let anchor = Vec3::new(0.0, 3.0, 0.0);
        let n0 = w.add_node(AvbdNode::pinned(anchor));
        let n1 = w.add_node(AvbdNode::dynamic(Vec3::new(1.0, 3.0, 0.0), 50.0)); // heavy 50kg weight
        w.add_pin_constraint(AvbdPinConstraint::new(n0, anchor, AvbdStiffness::Infinite));
        w.add_distance_constraint(AvbdDistanceConstraint::new(
            n0,
            n1,
            1.0,
            AvbdStiffness::Infinite,
        ));

        for _ in 0..90 {
            w.step(1.0 / 60.0);
        }

        let len = (w.nodes[n1].position - w.nodes[n0].position).length();
        assert!(
            (len - 1.0).abs() < 2.0e-3,
            "infinite-stiffness pendulum drifted under 50kg load: len={len}"
        );
        assert!(w.nodes[n1].position.is_finite());
    }

    #[test]
    fn extreme_10000_to_1_stiffness_ratio_and_two_way_rigid_coupling() {
        let mut w = AvbdWorld::new(AvbdConfig {
            substeps: 2,
            primal_iterations: 8,
            dual_iterations: 5,
            floor_y: Some(0.0),
            ..AvbdConfig::default()
        });

        // Kinematic skeleton anchor at y=3.0
        let n_root = w.add_node(AvbdNode::pinned(Vec3::new(0.0, 3.0, 0.0)));
        // Soft tendon (k = 100 N/m) -> intermediate node -> stiff/infinite rigid link (k_eff >= 1e6 -> 10,000:1+)
        let n_soft = w.add_node(AvbdNode::dynamic(Vec3::new(0.0, 2.5, 0.0), 0.2));
        let n_stiff = w.add_node(AvbdNode::dynamic(Vec3::new(0.0, 2.0, 0.0), 5.0));

        w.add_distance_constraint(AvbdDistanceConstraint::new(
            n_root,
            n_soft,
            0.5,
            AvbdStiffness::Finite(100.0),
        ));
        w.add_distance_constraint(AvbdDistanceConstraint::new(
            n_soft,
            n_stiff,
            0.5,
            AvbdStiffness::Finite(1_000_000.0), // 10,000:1 stiffness ratio!
        ));

        // Attach a dynamic rigid box off-center to n_stiff so two-way torque swings the box and pulls the tendon
        let box_id = w.add_body(AvbdRigidBody::dynamic_box(
            Vec3::new(0.4, 1.5, 0.0),
            Vec3::splat(0.25),
            4.0,
        ));
        w.add_rigid_attachment(AvbdRigidAttachConstraint::new(
            n_stiff,
            box_id,
            Vec3::new(-0.25, 0.25, 0.0),
            AvbdStiffness::Infinite,
        ));

        for _ in 0..60 {
            let rep = w.step(1.0 / 60.0);
            assert!(rep.max_constraint_residual.is_finite());
        }

        for n in &w.nodes {
            assert!(n.position.is_finite(), "node non-finite: {:?}", n.position);
        }
        assert!(w.bodies[box_id].position.is_finite());
        // Stiff link should stay close to 0.5m despite 10,000:1 ratio & attached 4kg rigid box
        let stiff_len = (w.nodes[n_stiff].position - w.nodes[n_soft].position).length();
        assert!(
            (stiff_len - 0.5).abs() < 2.0e-2,
            "10,000:1 stiff link stretched excessively: {stiff_len}"
        );
        // Box must swing under gravity & impart angular velocity
        assert!(w.bodies[box_id].orientation != Quat::IDENTITY);
        // Soft tendon must stretch under heavy rigid load while stiff link holds
        let soft_len = (w.nodes[n_soft].position - w.nodes[n_root].position).length();
        assert!(
            soft_len > 0.55,
            "soft tendon expected to stretch under load, got {soft_len}"
        );
    }

    #[test]
    fn high_velocity_impact_remains_finite_above_floor() {
        let mut w = AvbdWorld::new(AvbdConfig {
            substeps: 4,
            primal_iterations: 6,
            dual_iterations: 4,
            floor_y: Some(0.0),
            ..AvbdConfig::default()
        });

        let mut ball = AvbdRigidBody::dynamic_sphere(Vec3::new(0.0, 2.0, 0.0), 0.3, 2.0);
        ball.linear_velocity = Vec3::new(0.0, -60.0, 0.0);
        let bi = w.add_body(ball);

        let mut particle = AvbdNode::dynamic(Vec3::new(1.0, 1.5, 0.0), 0.5);
        particle.velocity = Vec3::new(0.0, -50.0, 0.0);
        let ni = w.add_node(particle);

        for _ in 0..30 {
            w.step(1.0 / 60.0);
        }

        assert!(w.bodies[bi].position.is_finite());
        assert!(
            w.bodies[bi].position.y >= 0.25,
            "ball tunneled floor: {}",
            w.bodies[bi].position.y
        );
        assert!(w.nodes[ni].position.is_finite());
        assert!(
            w.nodes[ni].position.y >= -1.0e-2,
            "node tunneled floor: {}",
            w.nodes[ni].position.y
        );
    }

    #[test]
    fn coulomb_friction_rigid_stacking_and_slope_stick_vs_slip() {
        // 1. Two stacked boxes on flat floor remain stacked cleanly
        let mut stack_w = AvbdWorld::new(AvbdConfig {
            substeps: 2,
            primal_iterations: 8,
            dual_iterations: 4,
            floor_y: Some(0.0),
            floor_friction: 0.8,
            ..AvbdConfig::default()
        });
        let b0 = stack_w.add_body(AvbdRigidBody::dynamic_box(
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::splat(0.5),
            5.0,
        ));
        let b1 = stack_w.add_body(AvbdRigidBody::dynamic_box(
            Vec3::new(0.0, 1.51, 0.0),
            Vec3::splat(0.5),
            2.0,
        ));
        for _ in 0..60 {
            stack_w.step(1.0 / 60.0);
        }
        assert!(
            stack_w.bodies[b0].position.y > 0.45 && stack_w.bodies[b0].position.y < 0.55,
            "bottom box y out of bounds: {}",
            stack_w.bodies[b0].position.y
        );
        assert!(
            stack_w.bodies[b1].position.y > 1.40 && stack_w.bodies[b1].position.y < 1.60,
            "top stacked box y out of bounds: {}",
            stack_w.bodies[b1].position.y
        );

        // 2. Slope test: angle ~20 deg (tan(20°) ≈ 0.364) -> mu=0.8 sticks, mu=0.1 slides!
        let angle = 20.0_f32.to_radians();
        let slope_n = Vec3::new(angle.sin(), angle.cos(), 0.0).normalize();
        let make_slope_world = |mu: f32| {
            let mut w = AvbdWorld::new(AvbdConfig {
                floor_y: None,
                substeps: 2,
                primal_iterations: 8,
                dual_iterations: 4,
                ..AvbdConfig::default()
            });
            w.add_static_plane(Vec3::ZERO, slope_n, mu);
            let mut n = AvbdNode::dynamic(slope_n * 0.01, 1.0);
            n.friction = mu;
            n.radius = 0.01;
            w.add_node(n);
            w
        };

        let mut sticky = make_slope_world(0.8);
        let mut slippery = make_slope_world(0.1);
        for _ in 0..45 {
            sticky.step(1.0 / 60.0);
            slippery.step(1.0 / 60.0);
        }
        assert!(
            sticky.nodes[0].position.x < 0.05,
            "high-friction node should stick on 20deg slope, moved x={}",
            sticky.nodes[0].position.x
        );
        assert!(
            slippery.nodes[0].position.x > 0.3,
            "low-friction node should slide down 20deg slope, moved x={}",
            slippery.nodes[0].position.x
        );
    }

    #[test]
    fn otis_muscle_fiber_contraction_preserves_volume() {
        let mut w = AvbdWorld::new(AvbdConfig {
            gravity: Vec3::ZERO,
            floor_y: None,
            substeps: 2,
            primal_iterations: 8,
            dual_iterations: 6,
            ..AvbdConfig::default()
        });

        // Build a 2-tet prism/tetrahedron block aligned along Y axis so contracting Y bulges X/Z
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        for (i, &p) in verts.iter().enumerate() {
            // Pin base face vertices 0..=2 in Y? Just pin vertex 0 completely so rigid translation is fixed
            let n = if i == 0 {
                AvbdNode::pinned(p)
            } else {
                AvbdNode::dynamic(p, 0.5)
            };
            w.add_node(n);
        }
        let mut tet = AvbdTetMuscleElement::from_rest_positions(
            [0, 1, 2, 3],
            verts[0],
            verts[1],
            verts[2],
            verts[3],
            20_000.0,
            0.499, // near-incompressible -> AL volume preservation
            Vec3::Y,
            80_000.0,
        )
        .expect("valid tet");
        tet.activation = 1.0;
        let ti = w.add_tet_muscle(tet, None);

        for _ in 0..45 {
            w.step(1.0 / 60.0);
        }

        let det_f = w.tet_muscles[ti].det_f(&w.nodes);
        assert!(
            (det_f - 1.0).abs() < 0.08,
            "OTiS muscle tet failed volume preservation under full contraction: det(F)={det_f}"
        );
        // Active contraction along Y should pull top vertex 3 downward (y < 1.0)
        assert!(
            w.nodes[3].position.y < 0.96,
            "activated muscle fiber should contract axially, got y={}",
            w.nodes[3].position.y
        );
        // Lateral expansion (bulging) in X/Z to conserve volume
        assert!(
            w.nodes[1].position.x > 1.01 || w.nodes[2].position.z > 1.01,
            "volume-preserving contraction should bulge laterally: v1={:?}, v2={:?}",
            w.nodes[1].position,
            w.nodes[2].position
        );
    }

    #[test]
    fn ragdoll_ball_socket_cone_limit_enforced_without_drift() {
        let mut w = AvbdWorld::new(AvbdConfig {
            substeps: 2,
            primal_iterations: 8,
            dual_iterations: 6,
            floor_y: None,
            ..AvbdConfig::default()
        });
        let pelvis = w.add_body(AvbdRigidBody::kinematic(
            Vec3::new(0.0, 2.0, 0.0),
            Quat::IDENTITY,
            AvbdRigidCollider::None,
        ));
        let mut thigh =
            AvbdRigidBody::dynamic_box(Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.1, 0.4, 0.1), 5.0);
        thigh.angular_velocity = Vec3::new(0.0, 0.0, 6.0);
        let thigh_id = w.add_body(thigh);

        let joint = AvbdRigidJointConstraint::ball_socket(
            pelvis,
            thigh_id,
            Vec3::new(0.0, -0.1, 0.0),
            Vec3::new(0.0, 0.4, 0.0),
            AvbdStiffness::Infinite,
        )
        .with_cone_limit(Vec3::NEG_Y, Vec3::NEG_Y, 0.45);
        w.add_rigid_joint(joint);

        for _ in 0..45 {
            w.step(1.0 / 60.0);
        }

        let socket_a = w.bodies[pelvis].world_point(Vec3::new(0.0, -0.1, 0.0));
        let socket_b = w.bodies[thigh_id].world_point(Vec3::new(0.0, 0.4, 0.0));
        assert!(
            socket_a.distance(socket_b) < 5.0e-3,
            "hard ragdoll socket drifted: {}",
            socket_a.distance(socket_b)
        );
        let axis_a = w.bodies[pelvis].orientation * Vec3::NEG_Y;
        let axis_b = w.bodies[thigh_id].orientation * Vec3::NEG_Y;
        let angle = axis_a.dot(axis_b).clamp(-1.0, 1.0).acos();
        assert!(
            angle <= 0.55,
            "ragdoll cone limit exceeded: angle={angle} rad > 0.55"
        );
    }

    /// Reference O(N_nodes*N_bodies + N_bodies^2) brute-force contact generator for exact parity & benches.
    fn generate_contacts_bruteforce_oracle(
        world: &AvbdWorld,
        y_nodes: &[Vec3],
        y_body_pos: &[Vec3],
    ) -> Vec<AvbdContactConstraint> {
        let mut out = Vec::new();
        let init_kp = world.config.initial_penalty.max(25_000.0);

        if let Some(fy) = world.config.floor_y {
            for (ni, node) in world.nodes.iter().enumerate() {
                if node.is_pinned() {
                    continue;
                }
                let margin = node.radius;
                if node.position.y - margin < fy + 0.02 || y_nodes[ni].y - margin < fy + 0.02 {
                    out.push(AvbdContactConstraint {
                        kind: AvbdContactKind::NodePlane {
                            node: ni,
                            plane_y: fy,
                        },
                        normal: Vec3::Y,
                        friction: node.friction.max(0.0).min(world.config.floor_friction),
                        lambda_n: 0.0,
                        penalty_n: init_kp,
                        lambda_t: Vec3::ZERO,
                        penalty_t: init_kp,
                    });
                }
            }
        }

        for (ni, node) in world.nodes.iter().enumerate() {
            if node.is_pinned() {
                continue;
            }
            for sp in &world.static_planes {
                let d_cur = (node.position - sp.point).dot(sp.normal) - node.radius;
                let d_pred = (y_nodes[ni] - sp.point).dot(sp.normal) - node.radius;
                if d_cur < 0.02 || d_pred < 0.02 {
                    out.push(AvbdContactConstraint {
                        kind: AvbdContactKind::NodeInclinedPlane {
                            node: ni,
                            plane_point: sp.point,
                            plane_normal: sp.normal,
                        },
                        normal: sp.normal,
                        friction: sp.friction.min(node.friction).max(0.0),
                        lambda_n: 0.0,
                        penalty_n: init_kp,
                        lambda_t: Vec3::ZERO,
                        penalty_t: init_kp,
                    });
                }
            }
        }

        for (ni, node) in world.nodes.iter().enumerate() {
            if node.is_pinned() {
                continue;
            }
            for (bi, body) in world.bodies.iter().enumerate() {
                if matches!(body.collider, AvbdRigidCollider::None) {
                    continue;
                }
                let (n, sd) =
                    body.collider
                        .eval_sdf(body.position, body.orientation, node.position);
                if sd - node.radius < 0.03 {
                    let contact_world = node.position - n * sd;
                    let local_anchor =
                        body.orientation.conjugate() * (contact_world - body.position);
                    out.push(AvbdContactConstraint {
                        kind: AvbdContactKind::NodeRigid {
                            node: ni,
                            body: bi,
                            local_anchor,
                        },
                        normal: n,
                        friction: node.friction.max(body.friction),
                        lambda_n: 0.0,
                        penalty_n: init_kp,
                        lambda_t: Vec3::ZERO,
                        penalty_t: init_kp,
                    });
                }
            }
        }

        for (bi, body) in world.bodies.iter().enumerate() {
            if body.is_kinematic || body.inv_mass <= 0.0 {
                continue;
            }
            let corners = body.collider.support_corners_local();
            if let Some(fy) = world.config.floor_y {
                for &lp in &corners {
                    let wp = body.world_point(lp);
                    let yp = y_body_pos[bi] + body.orientation * lp;
                    if wp.y < fy + 0.03 || yp.y < fy + 0.03 {
                        out.push(AvbdContactConstraint {
                            kind: AvbdContactKind::RigidPlane {
                                body: bi,
                                local_point: lp,
                                plane_point: Vec3::new(wp.x, fy, wp.z),
                                plane_normal: Vec3::Y,
                            },
                            normal: Vec3::Y,
                            friction: body.friction.min(world.config.floor_friction),
                            lambda_n: 0.0,
                            penalty_n: init_kp,
                            lambda_t: Vec3::ZERO,
                            penalty_t: init_kp,
                        });
                    }
                }
            }
            for sp in &world.static_planes {
                for &lp in &corners {
                    let wp = body.world_point(lp);
                    let yp = y_body_pos[bi] + body.orientation * lp;
                    let d_cur = (wp - sp.point).dot(sp.normal);
                    let d_pred = (yp - sp.point).dot(sp.normal);
                    if d_cur < 0.03 || d_pred < 0.03 {
                        out.push(AvbdContactConstraint {
                            kind: AvbdContactKind::RigidPlane {
                                body: bi,
                                local_point: lp,
                                plane_point: sp.point,
                                plane_normal: sp.normal,
                            },
                            normal: sp.normal,
                            friction: body.friction.min(sp.friction),
                            lambda_n: 0.0,
                            penalty_n: init_kp,
                            lambda_t: Vec3::ZERO,
                            penalty_t: init_kp,
                        });
                    }
                }
            }
        }

        for bi in 0..world.bodies.len() {
            for bj in (bi + 1)..world.bodies.len() {
                let a = &world.bodies[bi];
                let b = &world.bodies[bj];
                if (a.is_kinematic && b.is_kinematic)
                    || matches!(a.collider, AvbdRigidCollider::None)
                    || matches!(b.collider, AvbdRigidCollider::None)
                {
                    continue;
                }
                let mu_f = 0.5 * (a.friction + b.friction);
                match (a.collider, b.collider) {
                    (
                        AvbdRigidCollider::Sphere { radius: ra },
                        AvbdRigidCollider::Sphere { radius: rb },
                    ) => {
                        let d = a.position - b.position;
                        let dist = d.length();
                        let sum_r = ra + rb;
                        if dist < sum_r + 0.03 {
                            let n = if dist > 1.0e-6 { d / dist } else { Vec3::Y };
                            let la = a.orientation.conjugate() * (-n * ra);
                            let lb = b.orientation.conjugate() * (n * rb);
                            out.push(AvbdContactConstraint {
                                kind: AvbdContactKind::RigidRigid {
                                    body_a: bi,
                                    body_b: bj,
                                    local_point_a: la,
                                    local_point_b: lb,
                                },
                                normal: n,
                                friction: mu_f,
                                lambda_n: 0.0,
                                penalty_n: init_kp,
                                lambda_t: Vec3::ZERO,
                                penalty_t: init_kp,
                            });
                        }
                    }
                    (
                        AvbdRigidCollider::Box { half_extents: he_a },
                        AvbdRigidCollider::Box { half_extents: he_b },
                    ) => {
                        append_box_box_contacts(bi, bj, a, b, he_a, he_b, mu_f, init_kp, &mut out);
                    }
                    _ => {
                        for &lp_a in &a.collider.support_corners_local() {
                            let wp_a = a.world_point(lp_a);
                            let (n_b, sd) = b.collider.eval_sdf(b.position, b.orientation, wp_a);
                            if sd < 0.025 {
                                let wp_b = wp_a - n_b * sd;
                                let lp_b = b.orientation.conjugate() * (wp_b - b.position);
                                out.push(AvbdContactConstraint {
                                    kind: AvbdContactKind::RigidRigid {
                                        body_a: bi,
                                        body_b: bj,
                                        local_point_a: lp_a,
                                        local_point_b: lp_b,
                                    },
                                    normal: n_b,
                                    friction: mu_f,
                                    lambda_n: 0.0,
                                    penalty_n: init_kp,
                                    lambda_t: Vec3::ZERO,
                                    penalty_t: init_kp,
                                });
                            }
                        }
                        for &lp_b in &b.collider.support_corners_local() {
                            let wp_b = b.world_point(lp_b);
                            let (n_a, sd) = a.collider.eval_sdf(a.position, a.orientation, wp_b);
                            if sd < 0.025 {
                                let wp_a = wp_b - n_a * sd;
                                let lp_a = a.orientation.conjugate() * (wp_a - a.position);
                                out.push(AvbdContactConstraint {
                                    kind: AvbdContactKind::RigidRigid {
                                        body_a: bi,
                                        body_b: bj,
                                        local_point_a: lp_a,
                                        local_point_b: lp_b,
                                    },
                                    normal: -n_a,
                                    friction: mu_f,
                                    lambda_n: 0.0,
                                    penalty_n: init_kp,
                                    lambda_t: Vec3::ZERO,
                                    penalty_t: init_kp,
                                });
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn build_avbd_1k_node_200_body_world() -> AvbdWorld {
        let mut w = AvbdWorld::new(AvbdConfig {
            substeps: 1,
            primal_iterations: 4,
            dual_iterations: 2,
            floor_y: Some(0.0),
            ..AvbdConfig::default()
        });
        for i in 0..1_000 {
            let x = (i % 40) as f32 * 0.65;
            let z = (i / 40) as f32 * 0.65;
            let y = 0.25 + ((i * 7) % 5) as f32 * 0.12;
            let mut n = AvbdNode::dynamic(Vec3::new(x, y, z), 0.25);
            n.radius = 0.08;
            w.add_node(n);
            if i % 40 > 0 {
                w.add_distance_constraint(AvbdDistanceConstraint::new(
                    i - 1,
                    i,
                    0.65,
                    AvbdStiffness::Finite(2_000.0),
                ));
            }
        }
        for bi in 0..200 {
            let x = (bi % 20) as f32 * 1.3 + 0.15;
            let z = (bi / 20) as f32 * 1.6 + 0.15;
            let y = 0.35 + (bi % 3) as f32 * 0.28;
            let mut body = match bi % 4 {
                0 => {
                    let mut b = AvbdRigidBody::dynamic_box(
                        Vec3::new(x, y, z),
                        Vec3::new(0.28, 0.22, 0.25),
                        3.0,
                    );
                    b.orientation = Quat::from_euler(
                        bevy_math::EulerRot::XYZ,
                        0.2 * (bi as f32 % 5.0),
                        0.3 * (bi as f32 % 4.0),
                        0.15,
                    )
                    .normalize();
                    b
                }
                1 => AvbdRigidBody::dynamic_sphere(Vec3::new(x, y, z), 0.26, 2.5),
                2 => {
                    let mut b = AvbdRigidBody::dynamic_box(
                        Vec3::new(x, y, z),
                        Vec3::new(0.2, 0.3, 0.2),
                        2.0,
                    );
                    b.collider = AvbdRigidCollider::CapsuleY {
                        half_height: 0.25,
                        radius: 0.18,
                    };
                    b.orientation = Quat::from_rotation_z(0.35).normalize();
                    b
                }
                _ => {
                    // Place adjacent pair close enough to produce real rigid-rigid contacts.
                    AvbdRigidBody::dynamic_box(
                        Vec3::new(x - 0.9, y, z),
                        Vec3::new(0.25, 0.25, 0.25),
                        2.0,
                    )
                }
            };
            body.prev_position = body.position;
            body.prev_orientation = body.orientation;
            w.add_body(body);
        }
        w
    }

    #[test]
    fn avbd_sap_contact_parity_zero_steady_alloc_and_nonfinite_safety() {
        let mut w = build_avbd_1k_node_200_body_world();
        let y_nodes: Vec<Vec3> = w.nodes.iter().map(|n| n.position).collect();
        let y_body_pos: Vec<Vec3> = w.bodies.iter().map(|b| b.position).collect();

        let oracle = generate_contacts_bruteforce_oracle(&w, &y_nodes, &y_body_pos);
        let mut scratch = AvbdStepScratch {
            y_nodes: y_nodes.clone(),
            y_body_pos: y_body_pos.clone(),
            ..AvbdStepScratch::default()
        };
        w.generate_contacts_into(&mut scratch);

        assert!(
            !oracle.is_empty(),
            "expected non-empty contacts in 1k-node/200-body scene"
        );
        assert_eq!(
            scratch.contacts, oracle,
            "1D X-axis SAP contacts must match brute-force oracle identically"
        );

        // Warm up scratch & CSR cache, then verify steady-state capacities stay stable (0 reallocs).
        w.step(1.0 / 60.0);
        w.step(1.0 / 60.0);
        let cap_y_nodes = w.step_scratch.y_nodes.capacity();
        let cap_y_bodies = w.step_scratch.y_body_pos.capacity();
        let cap_sap_nodes = w.step_scratch.sap_nodes.capacity();
        let cap_sap_bodies = w.step_scratch.sap_bodies.capacity();
        let ptr_node_dist = w.csr_cache.node_dist.data.as_ptr();
        for _ in 0..4 {
            w.step(1.0 / 60.0);
        }
        assert_eq!(w.step_scratch.y_nodes.capacity(), cap_y_nodes);
        assert_eq!(w.step_scratch.y_body_pos.capacity(), cap_y_bodies);
        assert_eq!(w.step_scratch.sap_nodes.capacity(), cap_sap_nodes);
        assert_eq!(w.step_scratch.sap_bodies.capacity(), cap_sap_bodies);
        assert_eq!(
            w.csr_cache.node_dist.data.as_ptr(),
            ptr_node_dist,
            "cached CSR must not rebuild when topology is unchanged"
        );

        // Adding a new constraint must invalidate CSR cache cleanly.
        w.add_distance_constraint(AvbdDistanceConstraint::new(
            0,
            2,
            1.0,
            AvbdStiffness::Finite(1_000.0),
        ));
        assert!(w.csr_cache.topology_dirty);
        w.step(1.0 / 60.0);
        assert!(!w.csr_cache.topology_dirty);

        // NaN / Inf AABBs must never panic in SAP sort or broadphase.
        let mut bad_w = AvbdWorld::new(AvbdConfig {
            floor_y: None,
            ..AvbdConfig::default()
        });
        bad_w.add_node(AvbdNode::dynamic(Vec3::NAN, 1.0));
        bad_w.add_node(AvbdNode::dynamic(Vec3::INFINITY, 1.0));
        bad_w.add_node(AvbdNode::dynamic(Vec3::ZERO, 1.0));
        bad_w.add_body(AvbdRigidBody::dynamic_sphere(Vec3::NAN, 0.5, 1.0));
        bad_w.add_body(AvbdRigidBody::dynamic_box(
            Vec3::new(f32::INFINITY, 0.0, 0.0),
            Vec3::splat(0.5),
            1.0,
        ));
        bad_w.add_body(AvbdRigidBody::dynamic_sphere(Vec3::ZERO, 0.5, 1.0));
        let mut bad_scratch = AvbdStepScratch {
            y_nodes: bad_w.nodes.iter().map(|n| n.position).collect(),
            y_body_pos: bad_w.bodies.iter().map(|b| b.position).collect(),
            ..AvbdStepScratch::default()
        };
        bad_w.generate_contacts_into(&mut bad_scratch);
        // The finite node at (0,0,0) must still detect the finite sphere at (0,0,0).
        assert!(
            bad_scratch.contacts.iter().any(|c| matches!(
                c.kind,
                AvbdContactKind::NodeRigid { node: 2, body: 2, .. }
            )),
            "finite contact must survive alongside NaN/Inf AABBs"
        );
    }

    #[test]
    fn avbd_in_place_constraint_mutation_invalidates_csr_and_coloring() {
        let cfg = AvbdConfig {
            gravity: Vec3::ZERO,
            substeps: 1,
            primal_iterations: 6,
            dual_iterations: 3,
            floor_y: None,
            ..AvbdConfig::default()
        };
        let mut mutated = AvbdWorld::new(cfg);
        mutated.add_node(AvbdNode::pinned(Vec3::ZERO));
        mutated.add_node(AvbdNode::dynamic(Vec3::new(1.0, 0.0, 0.0), 1.0));
        mutated.add_node(AvbdNode::dynamic(Vec3::new(2.0, 0.0, 0.0), 1.0));
        mutated.add_distance_constraint(AvbdDistanceConstraint::new(
            0,
            1,
            1.0,
            AvbdStiffness::Finite(5_000.0),
        ));
        // Warm up CSR and graph coloring with constraint (0, 1).
        mutated.step(1.0 / 60.0);
        assert_eq!(mutated.nodes[2].position.x, 2.0);

        // Mutate the public constraint endpoint IN PLACE without changing `.len()`.
        mutated.distance_constraints[0].b = 2;
        mutated.distance_constraints[0].rest_length = 0.5;
        mutated.distance_constraints[0].lambda = 0.0;

        // Build a fresh reference world with identical state and constraint (0, 2).
        let mut fresh = AvbdWorld::new(cfg);
        fresh.nodes = mutated.nodes.clone();
        fresh.add_distance_constraint(AvbdDistanceConstraint::new(
            0,
            2,
            0.5,
            AvbdStiffness::Finite(5_000.0),
        ));
        fresh.prev_step_dt = mutated.prev_step_dt;

        mutated.step(1.0 / 60.0);
        fresh.step(1.0 / 60.0);

        assert!(
            mutated.nodes[2].position.x < 1.9,
            "node 2 must be pulled by in-place mutated constraint, got x={}",
            mutated.nodes[2].position.x
        );
        assert_ne!(
            mutated.nodes[0].color, mutated.nodes[2].color,
            "graph coloring must rebuild so endpoints 0 and 2 do not share a color"
        );
        assert_eq!(
            mutated.state_digest(),
            fresh.state_digest(),
            "in-place constraint edit must match fresh world bit-for-bit"
        );
    }

    #[test]
    fn avbd_sap_rotated_box_chebyshev_and_large_coord_ulp_parity() {
        // (a) 45-deg rotated Box-Box where local Chebyshev 0.025 projects to ~0.03394 > 0.031
        // along World-X (and 3D diagonal corner case projecting up to ~0.04157 along World-X).
        let rot45 = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
        let mut w_rot = AvbdWorld::new(AvbdConfig {
            floor_y: None,
            ..AvbdConfig::default()
        });
        let mut box_a = AvbdRigidBody::dynamic_box(Vec3::ZERO, Vec3::splat(0.5), 1.0);
        box_a.orientation = rot45;
        let mut box_b = AvbdRigidBody::dynamic_box(
            rot45 * Vec3::new(1.024, 1.024, 0.0),
            Vec3::splat(0.5),
            1.0,
        );
        box_b.orientation = rot45;
        // Also add the axis-aligned (1.024, 1.024, 0) rotated 45 deg around Z in-place.
        let mut box_c = AvbdRigidBody::dynamic_box(
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::splat(0.5),
            1.0,
        );
        box_c.orientation = rot45;
        let mut box_d = AvbdRigidBody::dynamic_box(
            Vec3::new(10.0 + 1.024, 1.024, 0.0),
            Vec3::splat(0.5),
            1.0,
        );
        box_d.orientation = rot45;
        // 3D diagonal corner-to-corner rotated so (1,1,1)/sqrt(3) aligns with +X (gap ~0.04157).
        let rot_diag =
            Quat::from_rotation_arc(Vec3::splat(1.0).normalize(), Vec3::X).normalize();
        let mut box_e = AvbdRigidBody::dynamic_box(Vec3::new(30.0, 0.0, 0.0), Vec3::splat(0.5), 1.0);
        box_e.orientation = rot_diag;
        let mut box_f = AvbdRigidBody::dynamic_box(
            Vec3::new(30.0, 0.0, 0.0) + rot_diag * Vec3::splat(1.024),
            Vec3::splat(0.5),
            1.0,
        );
        box_f.orientation = rot_diag;
        for b in [box_a, box_b, box_c, box_d, box_e, box_f] {
            w_rot.add_body(b);
        }
        let y_body_pos: Vec<Vec3> = w_rot.bodies.iter().map(|b| b.position).collect();
        let oracle_rot = generate_contacts_bruteforce_oracle(&w_rot, &[], &y_body_pos);
        let mut scratch_rot = AvbdStepScratch {
            y_body_pos,
            ..AvbdStepScratch::default()
        };
        w_rot.generate_contacts_into(&mut scratch_rot);
        let pair_01_count = oracle_rot
            .iter()
            .filter(|c| matches!(c.kind, AvbdContactKind::RigidRigid { body_a: 0, body_b: 1, .. }))
            .count();
        assert_eq!(pair_01_count, 4, "expected 4 rotated box-box corner contacts");
        let pair_45_count = oracle_rot
            .iter()
            .filter(|c| matches!(c.kind, AvbdContactKind::RigidRigid { body_a: 4, body_b: 5, .. }))
            .count();
        assert!(pair_45_count >= 2, "expected 3D diagonal box-box corner contacts");
        assert_eq!(
            scratch_rot.contacts, oracle_rot,
            "rotated box SAP contacts must match brute-force oracle identically"
        );

        // (b) Large-coordinate f32 ULP test: at x = 524288.0 (ulp = 0.0625), f32 addition
        // `524288.0 + 0.031` rounds down to `524288.0`; f64 SAP must preserve the contact.
        let mut w_big = AvbdWorld::new(AvbdConfig {
            floor_y: None,
            ..AvbdConfig::default()
        });
        let mut node = AvbdNode::dynamic(Vec3::new(524_288.0 + 0.0625, 0.0, 0.0), 1.0);
        node.radius = 0.01;
        w_big.add_node(node);
        w_big.add_body(AvbdRigidBody::dynamic_sphere(
            Vec3::new(524_288.0, 0.0, 0.0),
            0.03,
            1.0,
        ));
        let y_nodes = vec![w_big.nodes[0].position];
        let y_bodies = vec![w_big.bodies[0].position];
        let oracle_big = generate_contacts_bruteforce_oracle(&w_big, &y_nodes, &y_bodies);
        let mut scratch_big = AvbdStepScratch {
            y_nodes,
            y_body_pos: y_bodies,
            ..AvbdStepScratch::default()
        };
        w_big.generate_contacts_into(&mut scratch_big);
        assert_eq!(oracle_big.len(), 1, "expected 1 large-coord node-sphere contact");
        assert_eq!(
            scratch_big.contacts, oracle_big,
            "large-coordinate f64 SAP must match brute-force oracle identically"
        );
    }

    #[test]
    #[ignore = "release timing benchmark; run with --release -- --ignored --nocapture"]
    fn bench_avbd_1k_node_200_body_sap_vs_bruteforce() {
        let mut w = build_avbd_1k_node_200_body_world();
        w.step(1.0 / 60.0); // warmup CSR + scratch
        let y_nodes: Vec<Vec3> = w.nodes.iter().map(|n| n.position).collect();
        let y_body_pos: Vec<Vec3> = w.bodies.iter().map(|b| b.position).collect();

        // Measure BEFORE: brute-force contact generation + uncached Vec<Vec<usize>> CSR rebuild
        let mut bf_us = Vec::new();
        for _ in 0..15 {
            let t0 = std::time::Instant::now();
            let contacts = generate_contacts_bruteforce_oracle(
                std::hint::black_box(&w),
                std::hint::black_box(&y_nodes),
                std::hint::black_box(&y_body_pos),
            );
            let n_nodes = w.nodes.len();
            let mut node_dist: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
            for (ci, c) in w.distance_constraints.iter().enumerate() {
                if c.a < n_nodes {
                    node_dist[c.a].push(ci);
                }
                if c.b < n_nodes {
                    node_dist[c.b].push(ci);
                }
            }
            std::hint::black_box((contacts, node_dist));
            bf_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        bf_us.sort_by(f64::total_cmp);

        // Measure AFTER: SAP contact generation with reusable scratch (cached CSR = 0 work)
        let mut scratch = AvbdStepScratch {
            y_nodes: y_nodes.clone(),
            y_body_pos: y_body_pos.clone(),
            ..AvbdStepScratch::default()
        };
        w.generate_contacts_into(&mut scratch); // warmup
        let mut sap_us = Vec::new();
        for _ in 0..21 {
            let t0 = std::time::Instant::now();
            w.generate_contacts_into(std::hint::black_box(&mut scratch));
            std::hint::black_box(scratch.contacts.len());
            sap_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        sap_us.sort_by(f64::total_cmp);

        let bf_p50 = bf_us[bf_us.len() / 2];
        let bf_p99 = bf_us[(bf_us.len() - 1) * 99 / 100];
        let sap_p50 = sap_us[sap_us.len() / 2];
        let sap_p99 = sap_us[(sap_us.len() - 1) * 99 / 100];
        eprintln!(
            "BENCH_AVBD_1K_200: nodes=1000 bodies=200 contacts={} BEFORE_us(min={:.1}, p50={:.1}, p99={:.1}) AFTER_us(min={:.1}, p50={:.1}, p99={:.1}) speedup={:.1}x",
            scratch.contacts.len(),
            bf_us[0],
            bf_p50,
            bf_p99,
            sap_us[0],
            sap_p50,
            sap_p99,
            bf_p50 / sap_p50,
        );
    }
}
