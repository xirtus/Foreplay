// SPDX-License-Identifier: MPL-2.0
//! Unified World-Class Rigging & Animation Pipeline (`foreplay-core::persona_anim_rig`).
//!
//! Connects Foreplay's motion matching, full-body XPBD inverse kinematics, multi-actor
//! contextual alignment, crowd harmonic synthesis, and active-ragdoll Koopman LQR control
//! over a cache-coherent Structure-of-Arrays (`SoA`) [`PgaMotor3D`] joint substrate:
//!
//! 1. [`PgaMotor3D`] (`32` bytes, `bytemuck::Pod` / `Zeroable`):
//!    Projective Geometric Algebra (`R_{3,0,1}*`) rigid screw motor supporting exact
//!    Study-manifold normalization, `Mat4` export, composition, and helical [`PgaMotor3D::sclerp`].
//! 2. [`FourierHermiteGait448`] (`448` bytes, `112` `f32`s):
//!    Zero-clip 4-harmonic locomotion Fourier-Hermite synthesizer across `7` humanoid limb
//!    channels for `CrowdLod2` and `ImpostorLod3` simulation.
//! 3. [`AnimationBudgetAllocator`]:
//!    Significance-scaled LOD scheduler (`HeroLod0 = 60 Hz`, `NearLod1 = 30 Hz`,
//!    `CrowdLod2 = 15 Hz`, `ImpostorLod3 = 5 Hz`) with deterministic frame throttling and
//!    PBIK / cloth / hair / facial subsystem culling flags.
//! 4. [`KoopmanLqrBalance`]:
//!    Compact `6×6` Discrete Algebraic Riccati Equation (`DARE`) state-feedback balance
//!    controller bridging `foreplay-physics::euphoria_ragdoll` active-ragdoll concepts
//!    into the core animation pipeline (`< 2 µs`/character).
//! 5. [`UnifiedAnimRigPipeline`]:
//!    Cache-coherent SoA runtime uniting [`PoseSearchDatabase`], [`FullBodyPbikSolver`],
//!    [`ContextualAnimScene`], [`PgaMotor3D`] local/world joint buffers,
//!    [`FourierHermiteGait448`], [`KoopmanLqrBalance`], and [`AnimationBudgetAllocator`].

use std::f32::consts::{PI, TAU};

use bevy_math::{Mat4, Quat, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::controlrig_deformer::{
    FullBodyPbikSolver, PbikEffector, PbikJointLimit, PbikJointSetting, PbikSolverSettings,
};
use crate::ik_motion::{MotionCostWeights, MotionQuery, PoseSearchDatabase};
use crate::metahuman_contextual::{ContextualAnimScene, ContextualRole, ContextualTransform};
use crate::ragdoll_reflex_motion::{
    AirbornePoseOutput, CombatPartialPhysicsBlender, FullBodyPgaInertializer,
};
use crate::rollback::DeterministicStateHasher;

/// Default base simulation/render rate used by [`AnimationBudgetAllocator`].
pub const BASE_ANIM_HZ: u16 = 60;

/// Number of articulated limbs encoded in [`FourierHermiteGait448`].
pub const FOURIER_LIMB_COUNT: usize = 7;

/// Number of `f32` coefficients per limb in [`FourierHermiteGait448`] (`7 * 16 = 112`).
pub const FOURIER_FLOATS_PER_LIMB: usize = 16;

/// Number of Fourier harmonics (`k = 1..=4`) per limb in [`FourierHermiteGait448`].
pub const FOURIER_HARMONICS: usize = 4;

/// Total `f32` count in [`FourierHermiteGait448`] (`448` bytes).
pub const FOURIER_TOTAL_FLOATS: usize = FOURIER_LIMB_COUNT * FOURIER_FLOATS_PER_LIMB;

/// Canonical bone count for the built-in humanoid rig helper.
pub const HUMANOID_RIG_BONE_COUNT: usize = 16;

// ============================================================================
// 1. PgaMotor3D — 32-byte Projective Geometric Algebra Rigid Screw Motor
// ============================================================================

/// 32-byte Projective Geometric Algebra (`R_{3,0,1}*`) rigid screw motor.
///
/// Layout:
/// - `real = [s, e23, e31, e12]` (unit rotation rotor: `s = qw, e23 = -qx, e31 = -qy, e12 = -qz`)
/// - `dual = [e01, e02, e03, e0123]` (ideal translation bivector + pseudoscalar)
///
/// Half the memory footprint of a `64`-byte `Mat4`, supporting exact Study-manifold projection
/// (`normalized`), rigid composition (`compose`), direct `Mat4` skin matrix export (`to_mat4`),
/// and shortest-arc helical screw interpolation (`sclerp`) without linear translation shrinkage.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, PartialEq, Serialize, Deserialize, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct PgaMotor3D {
    /// Euclidean rotor part `[s, e23, e31, e12]`.
    pub real: [f32; 4],
    /// Ideal/dual part `[e01, e02, e03, e0123]`.
    pub dual: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PgaMotor3D>() == 32);

impl Default for PgaMotor3D {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl PgaMotor3D {
    /// Identity rigid motor (`real = [1, 0, 0, 0]`, `dual = [0, 0, 0, 0]`).
    pub const IDENTITY: Self = Self {
        real: [1.0, 0.0, 0.0, 0.0],
        dual: [0.0, 0.0, 0.0, 0.0],
    };

    /// Constructs a pure translation motor `T(pos) = 1 - 0.5 * (x e01 + y e02 + z e03)`.
    #[inline]
    #[must_use]
    pub fn from_translation(pos: Vec3) -> Self {
        if !pos.is_finite() {
            return Self::IDENTITY;
        }
        Self {
            real: [1.0, 0.0, 0.0, 0.0],
            dual: [-0.5 * pos.x, -0.5 * pos.y, -0.5 * pos.z, 0.0],
        }
    }

    /// Constructs a pure rotation motor around `axis` by `angle_rad` radians.
    #[inline]
    #[must_use]
    pub fn from_axis_angle(axis: Vec3, angle_rad: f32) -> Self {
        if !axis.is_finite() || !angle_rad.is_finite() {
            return Self::IDENTITY;
        }
        let n = axis.normalize_or_zero();
        if n.length_squared() < 1e-12 {
            return Self::IDENTITY;
        }
        let (sin_h, cos_h) = (0.5 * angle_rad).sin_cos();
        Self {
            real: [cos_h, -sin_h * n.x, -sin_h * n.y, -sin_h * n.z],
            dual: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Constructs a rigid motor `M = T(pos) * R(rot)` matching `rot * p + pos`.
    #[inline]
    #[must_use]
    pub fn from_pos_quat(pos: Vec3, rot: Quat) -> Self {
        let safe_pos = if pos.is_finite() { pos } else { Vec3::ZERO };
        let q = if rot.is_finite() && rot.length_squared() > 1e-12 {
            rot.normalize()
        } else {
            Quat::IDENTITY
        };

        Self {
            real: [q.w, -q.x, -q.y, -q.z],
            dual: [
                -0.5 * (safe_pos.x * q.w + safe_pos.y * q.z - safe_pos.z * q.y),
                -0.5 * (-safe_pos.x * q.z + safe_pos.y * q.w + safe_pos.z * q.x),
                -0.5 * (safe_pos.x * q.y - safe_pos.y * q.x + safe_pos.z * q.w),
                0.5 * (safe_pos.x * q.x + safe_pos.y * q.y + safe_pos.z * q.z),
            ],
        }
    }

    /// Reversal `~M` (negates the 6 bivector coordinates while keeping scalar `s` and `e0123`).
    #[inline]
    #[must_use]
    pub const fn reversed(&self) -> Self {
        Self {
            real: [self.real[0], -self.real[1], -self.real[2], -self.real[3]],
            dual: [-self.dual[0], -self.dual[1], -self.dual[2], self.dual[3]],
        }
    }

    /// Negates all 8 motor components (projectively identical rigid transform).
    #[inline]
    #[must_use]
    pub const fn negated(&self) -> Self {
        Self {
            real: [-self.real[0], -self.real[1], -self.real[2], -self.real[3]],
            dual: [-self.dual[0], -self.dual[1], -self.dual[2], -self.dual[3]],
        }
    }

    /// Returns the Study manifold residual `s*e0123 - e23*e01 - e31*e02 - e12*e03` (`0` on valid motors).
    #[inline]
    #[must_use]
    pub fn study_residual(&self) -> f32 {
        self.real[0] * self.dual[3]
            - self.real[1] * self.dual[0]
            - self.real[2] * self.dual[1]
            - self.real[3] * self.dual[2]
    }

    /// Projects this motor onto the exact unit Study manifold (`M * ~M = 1`).
    #[inline]
    #[must_use]
    pub fn normalized(&self) -> Self {
        if !self
            .real
            .iter()
            .chain(self.dual.iter())
            .all(|v| v.is_finite())
        {
            return Self::IDENTITY;
        }
        let norm2 = self.real[0] * self.real[0]
            + self.real[1] * self.real[1]
            + self.real[2] * self.real[2]
            + self.real[3] * self.real[3];
        if norm2 < 1e-24 {
            return Self::IDENTITY;
        }
        let inv_n = 1.0 / norm2.sqrt();
        let s = self.real[0] * inv_n;
        let e23 = self.real[1] * inv_n;
        let e31 = self.real[2] * inv_n;
        let e12 = self.real[3] * inv_n;
        let e01 = self.dual[0] * inv_n;
        let e02 = self.dual[1] * inv_n;
        let e03 = self.dual[2] * inv_n;
        let e0123 = self.dual[3] * inv_n;

        // Project out Study constraint residual d = s*e0123 - e23*e01 - e31*e02 - e12*e03.
        let d = s * e0123 - e23 * e01 - e31 * e02 - e12 * e03;
        Self {
            real: [s, e23, e31, e12],
            dual: [e01 + d * e23, e02 + d * e31, e03 + d * e12, e0123 - d * s],
        }
    }

    /// Rigid motor geometric product `self * rhs` (`self` applied after `rhs`, matching `self.to_mat4() * rhs.to_mat4()`).
    #[inline]
    #[must_use]
    pub fn compose(&self, rhs: &Self) -> Self {
        let [as_, ae23, ae31, ae12] = self.real;
        let [ae01, ae02, ae03, ae0123] = self.dual;
        let [bs, be23, be31, be12] = rhs.real;
        let [be01, be02, be03, be0123] = rhs.dual;

        Self {
            real: [
                as_ * bs - ae23 * be23 - ae31 * be31 - ae12 * be12,
                as_ * be23 + ae23 * bs - ae31 * be12 + ae12 * be31,
                as_ * be31 + ae23 * be12 + ae31 * bs - ae12 * be23,
                as_ * be12 - ae23 * be31 + ae31 * be23 + ae12 * bs,
            ],
            dual: [
                as_ * be01 - ae23 * be0123 - ae31 * be03 + ae12 * be02 + ae01 * bs - ae02 * be12
                    + ae03 * be31
                    - ae0123 * be23,
                as_ * be02 + ae23 * be03 - ae31 * be0123 - ae12 * be01 + ae01 * be12 + ae02 * bs
                    - ae03 * be23
                    - ae0123 * be31,
                as_ * be03 - ae23 * be02 + ae31 * be01 - ae12 * be0123 - ae01 * be31
                    + ae02 * be23
                    + ae03 * bs
                    - ae0123 * be12,
                as_ * be0123
                    + ae23 * be01
                    + ae31 * be02
                    + ae12 * be03
                    + ae01 * be23
                    + ae02 * be31
                    + ae03 * be12
                    + ae0123 * bs,
            ],
        }
    }

    /// Transforms a 3D point via the exact PGA sandwich product `M * P * ~M`.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let [s, e23, e31, e12] = self.real;
        let [e01, e02, e03, e0123] = self.dual;
        let s2 = s * s;
        let e23_2 = e23 * e23;
        let e31_2 = e31 * e31;
        let e12_2 = e12 * e12;

        let x = (s2 + e23_2 - e31_2 - e12_2) * p.x
            + 2.0 * (e23 * e31 + e12 * s) * p.y
            + 2.0 * (e12 * e23 - e31 * s) * p.z
            + 2.0 * (e03 * e31 - e02 * e12 - e01 * s - e0123 * e23);

        let y = 2.0 * (e23 * e31 - e12 * s) * p.x
            + (s2 - e23_2 + e31_2 - e12_2) * p.y
            + 2.0 * (e12 * e31 + e23 * s) * p.z
            + 2.0 * (e01 * e12 - e03 * e23 - e02 * s - e0123 * e31);

        let z = 2.0 * (e12 * e23 + e31 * s) * p.x
            + 2.0 * (e12 * e31 - e23 * s) * p.y
            + (s2 - e23_2 - e31_2 + e12_2) * p.z
            + 2.0 * (e02 * e23 - e01 * e31 - e03 * s - e0123 * e12);

        Vec3::new(x, y, z)
    }

    /// Rotates a free direction vector without translation (`R * v * ~R`).
    #[inline]
    #[must_use]
    pub fn transform_vector(&self, v: Vec3) -> Vec3 {
        let [s, e23, e31, e12] = self.real;
        let s2 = s * s;
        let e23_2 = e23 * e23;
        let e31_2 = e31 * e31;
        let e12_2 = e12 * e12;

        Vec3::new(
            (s2 + e23_2 - e31_2 - e12_2) * v.x
                + 2.0 * (e23 * e31 + e12 * s) * v.y
                + 2.0 * (e12 * e23 - e31 * s) * v.z,
            2.0 * (e23 * e31 - e12 * s) * v.x
                + (s2 - e23_2 + e31_2 - e12_2) * v.y
                + 2.0 * (e12 * e31 + e23 * s) * v.z,
            2.0 * (e12 * e23 + e31 * s) * v.x
                + 2.0 * (e12 * e31 - e23 * s) * v.y
                + (s2 - e23_2 - e31_2 + e12_2) * v.z,
        )
    }

    /// Extracts `(position, rotation)` from this motor.
    #[inline]
    #[must_use]
    pub fn to_pos_quat(&self) -> (Vec3, Quat) {
        let m = self.normalized();
        let pos = m.transform_point(Vec3::ZERO);
        let rot = Quat::from_xyzw(-m.real[1], -m.real[2], -m.real[3], m.real[0]).normalize();
        (pos, rot)
    }

    /// Converts this rigid motor directly to a column-major `4×4` homogeneous matrix (`Mat4`) with zero trig calls.
    #[inline]
    #[must_use]
    pub fn to_mat4(&self) -> Mat4 {
        let m = self.normalized();
        let [s, e23, e31, e12] = m.real;
        let [e01, e02, e03, e0123] = m.dual;
        let s2 = s * s;
        let e23_2 = e23 * e23;
        let e31_2 = e31 * e31;
        let e12_2 = e12 * e12;

        let x_axis = Vec4::new(
            s2 + e23_2 - e31_2 - e12_2,
            2.0 * (e23 * e31 - e12 * s),
            2.0 * (e12 * e23 + e31 * s),
            0.0,
        );
        let y_axis = Vec4::new(
            2.0 * (e23 * e31 + e12 * s),
            s2 - e23_2 + e31_2 - e12_2,
            2.0 * (e12 * e31 - e23 * s),
            0.0,
        );
        let z_axis = Vec4::new(
            2.0 * (e12 * e23 - e31 * s),
            2.0 * (e12 * e31 + e23 * s),
            s2 - e23_2 - e31_2 + e12_2,
            0.0,
        );
        let w_axis = Vec4::new(
            2.0 * (e03 * e31 - e02 * e12 - e01 * s - e0123 * e23),
            2.0 * (e01 * e12 - e03 * e23 - e02 * s - e0123 * e31),
            2.0 * (e02 * e23 - e01 * e31 - e03 * s - e0123 * e12),
            1.0,
        );

        Mat4::from_cols(x_axis, y_axis, z_axis, w_axis)
    }

    /// Closed-form exponential `exp(B)` mapping a 6D bivector `[e23, e31, e12, e01, e02, e03]` to a unit motor.
    #[inline]
    #[must_use]
    pub fn exp_bivector(b: [f32; 6]) -> Self {
        let [be23, be31, be12, be01, be02, be03] = b;
        let a2 = be23 * be23 + be31 * be31 + be12 * be12;
        let p = be23 * be01 + be31 * be02 + be12 * be03;

        if a2 < 1e-4 {
            // Stable small-angle Taylor series avoiding catastrophic f32 cancellation in (a*cos(a) - sin(a))/a^3.
            let a4 = a2 * a2;
            let cos_a = 1.0 - 0.5 * a2 + a4 / 24.0;
            let sinc = 1.0 - a2 / 6.0 + a4 / 120.0;
            let d_coef = -p * (1.0 / 3.0 - a2 / 30.0);
            return Self {
                real: [cos_a, sinc * be23, sinc * be31, sinc * be12],
                dual: [
                    sinc * be01 + d_coef * be23,
                    sinc * be02 + d_coef * be31,
                    sinc * be03 + d_coef * be12,
                    p * sinc,
                ],
            }
            .normalized();
        }

        let a = a2.sqrt();
        let (sin_a, cos_a) = a.sin_cos();
        let sinc = sin_a / a;
        let d_coef = p * (a * cos_a - sin_a) / (a2 * a);

        Self {
            real: [cos_a, sinc * be23, sinc * be31, sinc * be12],
            dual: [
                sinc * be01 + d_coef * be23,
                sinc * be02 + d_coef * be31,
                sinc * be03 + d_coef * be12,
                p * sinc,
            ],
        }
        .normalized()
    }

    /// Closed-form screw logarithm `log(M)` recovering the 6D generator `[e23, e31, e12, e01, e02, e03]`.
    #[inline]
    #[must_use]
    pub fn log_bivector(&self) -> [f32; 6] {
        let norm = self.normalized();
        let m = if norm.real[0] < 0.0 {
            norm.negated()
        } else {
            norm
        };
        let [s, e23, e31, e12] = m.real;
        let [e01, e02, e03, e0123] = m.dual;
        let a2 = e23 * e23 + e31 * e31 + e12 * e12;

        if a2 < 1e-4 {
            // Stable small-angle Taylor series avoiding catastrophic f32 cancellation in (a - s*alpha)/a^3.
            let a4 = a2 * a2;
            let k = 1.0 + a2 / 6.0 + (3.0 / 40.0) * a4;
            let c_u = e0123 * (1.0 / 3.0 + (2.0 / 15.0) * a2);
            return [
                k * e23,
                k * e31,
                k * e12,
                k * e01 + c_u * e23,
                k * e02 + c_u * e31,
                k * e03 + c_u * e12,
            ];
        }

        let a = a2.sqrt();
        let alpha = a.atan2(s);
        let inv_a = 1.0 / a;
        let k = alpha * inv_a;
        let c_u = e0123 * (a - s * alpha) * (inv_a * inv_a * inv_a);

        [
            k * e23,
            k * e31,
            k * e12,
            k * e01 + c_u * e23,
            k * e02 + c_u * e31,
            k * e03 + c_u * e12,
        ]
    }

    /// Geodesic screw-linear interpolation (`ScLERP`): `M(t) = A * exp(t * log(~A * B))`.
    ///
    /// Aligns `rhs` to `self`'s hemisphere for shortest-arc helical interpolation without
    /// linear translation chord shrinkage.
    #[inline]
    #[must_use]
    pub fn sclerp(&self, rhs: &Self, t: f32) -> Self {
        if !t.is_finite() {
            return self.normalized();
        }
        let a = self.normalized();
        let b = rhs.normalized();
        let dot = a.real[0] * b.real[0]
            + a.real[1] * b.real[1]
            + a.real[2] * b.real[2]
            + a.real[3] * b.real[3];
        let b_adj = if dot < 0.0 { b.negated() } else { b };
        let delta = a.reversed().compose(&b_adj);
        let mut biv = delta.log_bivector();
        for c in &mut biv {
            *c *= t;
        }
        a.compose(&Self::exp_bivector(biv)).normalized()
    }
}

// ============================================================================
// 2. FourierHermiteGait448 — 448-byte Zero-Clip Crowd Locomotion Synthesizer
// ============================================================================

/// Limb index inside [`FourierHermiteGait448`] matching the 7 core biomechanical limb groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum GaitLimb {
    Pelvis = 0,
    Torso = 1,
    Head = 2,
    LeftArm = 3,
    RightArm = 4,
    LeftLeg = 5,
    RightLeg = 6,
}

impl GaitLimb {
    /// All 7 limb channels in canonical order.
    pub const ALL: [Self; FOURIER_LIMB_COUNT] = [
        Self::Pelvis,
        Self::Torso,
        Self::Head,
        Self::LeftArm,
        Self::RightArm,
        Self::LeftLeg,
        Self::RightLeg,
    ];

    /// Index in `0..7`.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Unpacked 16-float (`64`-byte) 4-harmonic Fourier-Hermite channel parameters for one [`GaitLimb`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LimbFourierProfile {
    /// Mean offset/angle at walk speed.
    pub dc_walk: f32,
    /// Mean offset/angle at sprint speed.
    pub dc_sprint: f32,
    /// Cosine harmonic amplitudes (`k = 1, 2, 3, 4`) at walk speed.
    pub cos_walk: [f32; FOURIER_HARMONICS],
    /// Sine harmonic amplitudes (`k = 1, 2, 3, 4`) at walk speed.
    pub sin_walk: [f32; FOURIER_HARMONICS],
    /// Cosine harmonic amplitudes (`k = 1, 2, 3, 4`) at sprint speed (Hermite speed blend).
    pub cos_sprint: [f32; FOURIER_HARMONICS],
    /// Multiplier applied to sine harmonics across the walk-to-sprint Hermite blend.
    pub sprint_sin_gain: f32,
    /// Phase offset in radians (`PI` for contralateral anti-phase symmetry).
    pub phase_offset_rad: f32,
}

impl Default for LimbFourierProfile {
    fn default() -> Self {
        Self {
            dc_walk: 0.0,
            dc_sprint: 0.0,
            cos_walk: [0.0; FOURIER_HARMONICS],
            sin_walk: [0.0; FOURIER_HARMONICS],
            cos_sprint: [0.0; FOURIER_HARMONICS],
            sprint_sin_gain: 1.0,
            phase_offset_rad: 0.0,
        }
    }
}

impl LimbFourierProfile {
    /// Packs this profile into 16 contiguous `f32` values.
    #[must_use]
    pub const fn to_array(self) -> [f32; FOURIER_FLOATS_PER_LIMB] {
        [
            self.dc_walk,
            self.dc_sprint,
            self.cos_walk[0],
            self.cos_walk[1],
            self.cos_walk[2],
            self.cos_walk[3],
            self.sin_walk[0],
            self.sin_walk[1],
            self.sin_walk[2],
            self.sin_walk[3],
            self.cos_sprint[0],
            self.cos_sprint[1],
            self.cos_sprint[2],
            self.cos_sprint[3],
            self.sprint_sin_gain,
            self.phase_offset_rad,
        ]
    }

    /// Unpacks 16 contiguous `f32` values into a [`LimbFourierProfile`].
    #[must_use]
    pub const fn from_array(a: [f32; FOURIER_FLOATS_PER_LIMB]) -> Self {
        Self {
            dc_walk: a[0],
            dc_sprint: a[1],
            cos_walk: [a[2], a[3], a[4], a[5]],
            sin_walk: [a[6], a[7], a[8], a[9]],
            cos_sprint: [a[10], a[11], a[12], a[13]],
            sprint_sin_gain: a[14],
            phase_offset_rad: a[15],
        }
    }
}

/// 448-byte (`112` `f32`s) compact Fourier-Hermite crowd locomotion synthesizer (`M-007`).
///
/// Compresses walk/jog/sprint/grade locomotion clips for `CrowdLod2` and `ImpostorLod3`
/// characters into `7` limb channels × `16` floats (`4` Fourier harmonics + Hermite speed
/// blending + phase offset), evaluated via single-`sin_cos` Chebyshev harmonic recurrence.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FourierHermiteGait448 {
    /// Contiguous `112` `f32` coefficients (`7` limbs × `16` floats = `448` bytes).
    pub coeffs: [f32; FOURIER_TOTAL_FLOATS],
}

const _: () = assert!(std::mem::size_of::<FourierHermiteGait448>() == 448);

impl Default for FourierHermiteGait448 {
    fn default() -> Self {
        Self::default_humanoid()
    }
}

impl FourierHermiteGait448 {
    /// Creates a synthesizer directly from raw packed `112` coefficients.
    #[must_use]
    pub const fn from_raw(coeffs: [f32; FOURIER_TOTAL_FLOATS]) -> Self {
        Self { coeffs }
    }

    /// Returns a biomechanically tuned default humanoid walk-to-sprint Fourier-Hermite gait.
    #[must_use]
    pub fn default_humanoid() -> Self {
        let mut gait = Self {
            coeffs: [0.0; FOURIER_TOTAL_FLOATS],
        };

        // Pelvis: vertical/pitch double-frequency bounce (2*phi dominates), subtle stride lean.
        gait.set_limb_profile(
            GaitLimb::Pelvis,
            LimbFourierProfile {
                dc_walk: 0.015,
                dc_sprint: 0.045,
                cos_walk: [0.0, -0.025, 0.0, -0.005],
                sin_walk: [0.01, 0.018, 0.0, 0.003],
                cos_sprint: [0.0, -0.055, 0.0, -0.012],
                sprint_sin_gain: 1.65,
                phase_offset_rad: 0.0,
            },
        );

        // Torso: forward lean increases smoothly with speed; gentle counter-oscillation.
        gait.set_limb_profile(
            GaitLimb::Torso,
            LimbFourierProfile {
                dc_walk: 0.04,
                dc_sprint: 0.24,
                cos_walk: [0.02, 0.012, 0.004, 0.001],
                sin_walk: [-0.015, 0.008, -0.003, 0.001],
                cos_sprint: [0.045, 0.025, 0.008, 0.002],
                sprint_sin_gain: 1.5,
                phase_offset_rad: 0.0,
            },
        );

        // Head: slight pitch stabilization counteracting torso lean.
        gait.set_limb_profile(
            GaitLimb::Head,
            LimbFourierProfile {
                dc_walk: -0.02,
                dc_sprint: -0.12,
                cos_walk: [-0.01, -0.006, 0.002, 0.0],
                sin_walk: [0.008, -0.004, 0.001, 0.0],
                cos_sprint: [-0.022, -0.014, 0.004, 0.001],
                sprint_sin_gain: 1.35,
                phase_offset_rad: 0.0,
            },
        );

        // LeftArm: swings opposite LeftLeg (phase offset = PI).
        gait.set_limb_profile(
            GaitLimb::LeftArm,
            LimbFourierProfile {
                dc_walk: 0.04,
                dc_sprint: 0.14,
                cos_walk: [0.28, 0.04, -0.012, 0.004],
                sin_walk: [0.12, -0.025, 0.008, -0.002],
                cos_sprint: [0.68, 0.11, -0.03, 0.01],
                sprint_sin_gain: 1.85,
                phase_offset_rad: PI,
            },
        );

        // RightArm: swings opposite RightLeg (phase offset = 0).
        gait.set_limb_profile(
            GaitLimb::RightArm,
            LimbFourierProfile {
                dc_walk: 0.04,
                dc_sprint: 0.14,
                cos_walk: [0.28, 0.04, -0.012, 0.004],
                sin_walk: [0.12, -0.025, 0.008, -0.002],
                cos_sprint: [0.68, 0.11, -0.03, 0.01],
                sprint_sin_gain: 1.85,
                phase_offset_rad: 0.0,
            },
        );

        // LeftLeg: primary hip swing (phase offset = 0).
        gait.set_limb_profile(
            GaitLimb::LeftLeg,
            LimbFourierProfile {
                dc_walk: 0.03,
                dc_sprint: 0.12,
                cos_walk: [0.42, 0.075, -0.022, 0.006],
                sin_walk: [0.16, -0.04, 0.014, -0.004],
                cos_sprint: [0.88, 0.18, -0.055, 0.015],
                sprint_sin_gain: 1.9,
                phase_offset_rad: 0.0,
            },
        );

        // RightLeg: anti-phase hip swing (phase offset = PI).
        gait.set_limb_profile(
            GaitLimb::RightLeg,
            LimbFourierProfile {
                dc_walk: 0.03,
                dc_sprint: 0.12,
                cos_walk: [0.42, 0.075, -0.022, 0.006],
                sin_walk: [0.16, -0.04, 0.014, -0.004],
                cos_sprint: [0.88, 0.18, -0.055, 0.015],
                sprint_sin_gain: 1.9,
                phase_offset_rad: PI,
            },
        );

        gait
    }

    /// Writes a 16-float limb harmonic profile into the packed `448`-byte buffer.
    pub fn set_limb_profile(&mut self, limb: GaitLimb, profile: LimbFourierProfile) {
        let base = limb.index() * FOURIER_FLOATS_PER_LIMB;
        let arr = profile.to_array();
        self.coeffs[base..base + FOURIER_FLOATS_PER_LIMB].copy_from_slice(&arr);
    }

    /// Reads the 16-float limb harmonic profile for `limb`.
    #[must_use]
    pub fn limb_profile(&self, limb: GaitLimb) -> LimbFourierProfile {
        let base = limb.index() * FOURIER_FLOATS_PER_LIMB;
        let mut arr = [0.0_f32; FOURIER_FLOATS_PER_LIMB];
        arr.copy_from_slice(&self.coeffs[base..base + FOURIER_FLOATS_PER_LIMB]);
        LimbFourierProfile::from_array(arr)
    }

    /// Evaluates one limb's synthesized scalar gait angle (radians) at `(phase_rad, speed_mps, grade_rad)`.
    ///
    /// Uses a single `sin_cos` call plus exact angle-addition Chebyshev recurrence for harmonics `1..=4`,
    /// modulated by cubic Hermite envelopes across speed (`0 -> walk -> sprint`).
    #[inline]
    #[must_use]
    pub fn eval_limb(&self, limb: GaitLimb, phase_rad: f32, speed_mps: f32, grade_rad: f32) -> f32 {
        let base = limb.index() * FOURIER_FLOATS_PER_LIMB;
        let c = &self.coeffs[base..base + FOURIER_FLOATS_PER_LIMB];

        let speed = if speed_mps.is_finite() {
            speed_mps.max(0.0)
        } else {
            0.0
        };
        let grade = if grade_rad.is_finite() {
            grade_rad.clamp(-0.6, 0.6)
        } else {
            0.0
        };

        // Smooth Hermite ramp-up from standing idle (0..0.9 m/s) and walk-to-sprint (1.4..5.5 m/s).
        let u_idle = (speed / 0.9).clamp(0.0, 1.0);
        let idle_env = u_idle * u_idle * (3.0 - 2.0 * u_idle);

        let u_sprint = ((speed - 1.4) / 4.1).clamp(0.0, 1.0);
        let h_sprint = u_sprint * u_sprint * (3.0 - 2.0 * u_sprint);

        let dc = idle_env * (c[0] + (c[1] - c[0]) * h_sprint)
            + match limb {
                GaitLimb::Torso => 0.35 * grade,
                GaitLimb::Head => -0.15 * grade,
                GaitLimb::Pelvis => 0.08 * grade.abs(),
                _ => 0.0,
            };

        if idle_env <= 1e-6 {
            return dc;
        }

        let theta = phase_rad + c[15];
        let (s1, c1) = theta.sin_cos();

        // Chebyshev / angle-addition recurrence for cos(m*theta), sin(m*theta), m = 1..=4.
        let c2 = 2.0 * c1 * c1 - 1.0;
        let s2 = 2.0 * s1 * c1;
        let c3 = 2.0 * c1 * c2 - c1;
        let s3 = 2.0 * c1 * s2 - s1;
        let c4 = 2.0 * c1 * c3 - c2;
        let s4 = 2.0 * c1 * s3 - s2;

        let cos_m = [c1, c2, c3, c4];
        let sin_m = [s1, s2, s3, s4];
        let sin_gain = 1.0 + (c[14] - 1.0) * h_sprint;

        let mut sum = 0.0_f32;
        for m in 0..FOURIER_HARMONICS {
            let a_m = c[2 + m] + (c[10 + m] - c[2 + m]) * h_sprint;
            let b_m = c[6 + m] * sin_gain;
            sum += a_m * cos_m[m] + b_m * sin_m[m];
        }

        dc + idle_env * sum
    }

    /// Evaluates all `7` limbs for a single character phase, speed, and terrain grade.
    #[must_use]
    pub fn eval_all_limbs(&self, phase_rad: f32, speed_mps: f32, grade_rad: f32) -> [f32; 7] {
        [
            self.eval_limb(GaitLimb::Pelvis, phase_rad, speed_mps, grade_rad),
            self.eval_limb(GaitLimb::Torso, phase_rad, speed_mps, grade_rad),
            self.eval_limb(GaitLimb::Head, phase_rad, speed_mps, grade_rad),
            self.eval_limb(GaitLimb::LeftArm, phase_rad, speed_mps, grade_rad),
            self.eval_limb(GaitLimb::RightArm, phase_rad, speed_mps, grade_rad),
            self.eval_limb(GaitLimb::LeftLeg, phase_rad, speed_mps, grade_rad),
            self.eval_limb(GaitLimb::RightLeg, phase_rad, speed_mps, grade_rad),
        ]
    }

    /// Synthesizes `7` compact rigid joint [`PgaMotor3D`] transforms for zero-clip crowd LODs.
    #[must_use]
    pub fn synthesize_motors(
        &self,
        phase_rad: f32,
        speed_mps: f32,
        grade_rad: f32,
    ) -> [PgaMotor3D; 7] {
        let angles = self.eval_all_limbs(phase_rad, speed_mps, grade_rad);
        let pelvis_bob = angles[0];
        let leg_swing_avg = 0.5 * (angles[5] - angles[6]);

        [
            // Pelvis: vertical bob + subtle pelvic yaw twist
            PgaMotor3D::from_pos_quat(
                Vec3::new(0.0, pelvis_bob, 0.0),
                Quat::from_rotation_y(0.12 * leg_swing_avg),
            ),
            // Torso: sagittal lean + counter-twist
            PgaMotor3D::from_pos_quat(
                Vec3::ZERO,
                Quat::from_euler(
                    bevy_math::EulerRot::XYZ,
                    angles[1],
                    -0.10 * leg_swing_avg,
                    0.0,
                ),
            ),
            // Head: stabilization counter-pitch
            PgaMotor3D::from_pos_quat(Vec3::ZERO, Quat::from_rotation_x(angles[2])),
            // LeftArm
            PgaMotor3D::from_pos_quat(Vec3::ZERO, Quat::from_rotation_x(angles[3])),
            // RightArm
            PgaMotor3D::from_pos_quat(Vec3::ZERO, Quat::from_rotation_x(angles[4])),
            // LeftLeg
            PgaMotor3D::from_pos_quat(Vec3::ZERO, Quat::from_rotation_x(angles[5])),
            // RightLeg
            PgaMotor3D::from_pos_quat(Vec3::ZERO, Quat::from_rotation_x(angles[6])),
        ]
    }

    /// Synthesizes local `PgaMotor3D` poses for the canonical 16-bone humanoid skeleton.
    #[must_use]
    pub fn synthesize_humanoid16_locals(
        &self,
        phase_rad: f32,
        speed_mps: f32,
        grade_rad: f32,
        rest_locals: &[Vec3; HUMANOID_RIG_BONE_COUNT],
    ) -> [PgaMotor3D; HUMANOID_RIG_BONE_COUNT] {
        let a = self.eval_all_limbs(phase_rad, speed_mps, grade_rad);
        let speed_norm = (speed_mps / 4.5).clamp(0.0, 1.0);
        let pelvis_yaw = 0.10 * (a[5] - a[6]);

        // Knee flex peaks during leg swing-forward (positive thigh swing).
        let l_knee = (0.65 * a[5].max(0.0) + 0.18 * speed_norm).clamp(0.0, 1.65);
        let r_knee = (0.65 * a[6].max(0.0) + 0.18 * speed_norm).clamp(0.0, 1.65);
        // Elbow flex increases slightly with running speed.
        let l_elbow = -(0.22 + 0.65 * speed_norm + 0.25 * a[3].max(0.0)).clamp(0.0, 1.55);
        let r_elbow = -(0.22 + 0.65 * speed_norm + 0.25 * a[4].max(0.0)).clamp(0.0, 1.55);

        let rots = [
            Quat::from_rotation_y(pelvis_yaw), // 0: Pelvis
            Quat::from_rotation_x(0.5 * a[1]), // 1: Spine
            Quat::from_euler(bevy_math::EulerRot::XYZ, 0.5 * a[1], -pelvis_yaw, 0.0), // 2: Chest
            Quat::from_rotation_x(a[2]),       // 3: Head
            Quat::from_rotation_x(a[3]),       // 4: LeftUpperArm
            Quat::from_rotation_x(l_elbow),    // 5: LeftForearm
            Quat::IDENTITY,                    // 6: LeftHand
            Quat::from_rotation_x(a[4]),       // 7: RightUpperArm
            Quat::from_rotation_x(r_elbow),    // 8: RightForearm
            Quat::IDENTITY,                    // 9: RightHand
            Quat::from_rotation_x(a[5]),       // 10: LeftThigh
            Quat::from_rotation_x(l_knee),     // 11: LeftShin
            Quat::from_rotation_x(-0.25 * l_knee), // 12: LeftFoot
            Quat::from_rotation_x(a[6]),       // 13: RightThigh
            Quat::from_rotation_x(r_knee),     // 14: RightShin
            Quat::from_rotation_x(-0.25 * r_knee), // 15: RightFoot
        ];

        let mut out = [PgaMotor3D::IDENTITY; HUMANOID_RIG_BONE_COUNT];
        for (idx, (pos, rot)) in rest_locals.iter().zip(rots.iter()).enumerate() {
            let p = if idx == 0 {
                *pos + Vec3::new(0.0, a[0], 0.0)
            } else {
                *pos
            };
            out[idx] = PgaMotor3D::from_pos_quat(p, *rot);
        }
        out
    }

    /// Evaluates one limb across `phases` in 4-wide chunks for SIMD-friendly crowd loops.
    pub fn batch_eval_phases_4wide(
        &self,
        limb: GaitLimb,
        phases: &[f32],
        speed_mps: f32,
        grade_rad: f32,
        out: &mut [f32],
    ) {
        let len = phases.len().min(out.len());
        let mut p_chunks = phases[..len].chunks_exact(4);
        let mut o_chunks = out[..len].chunks_exact_mut(4);
        for (pc, oc) in p_chunks.by_ref().zip(o_chunks.by_ref()) {
            oc[0] = self.eval_limb(limb, pc[0], speed_mps, grade_rad);
            oc[1] = self.eval_limb(limb, pc[1], speed_mps, grade_rad);
            oc[2] = self.eval_limb(limb, pc[2], speed_mps, grade_rad);
            oc[3] = self.eval_limb(limb, pc[3], speed_mps, grade_rad);
        }
        for (p, o) in p_chunks
            .remainder()
            .iter()
            .zip(o_chunks.into_remainder().iter_mut())
        {
            *o = self.eval_limb(limb, *p, speed_mps, grade_rad);
        }
    }
}

// ============================================================================
// 3. AnimationBudgetAllocator — Significance-Scaled LOD Tick & Feature Culling
// ============================================================================

/// Animation LOD tier governing evaluation frequency and active rigging subsystems.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub enum AnimLodTier {
    /// Full hero fidelity (`60 Hz` tick, PBIK + cloth + strand hair + facial rig).
    #[default]
    HeroLod0 = 0,
    /// Near-camera character (`30 Hz` tick, PBIK + facial rig, heavy cloth/hair culled).
    NearLod1 = 1,
    /// Mid-range crowd character (`15 Hz` tick, Fourier-Hermite synthesis, PBIK/cloth/hair culled).
    CrowdLod2 = 2,
    /// Distant impostor character (`5 Hz` tick, Fourier-Hermite synthesis, all secondary sim culled).
    ImpostorLod3 = 3,
}

impl AnimLodTier {
    /// Target animation evaluation frequency in Hertz (`60`, `30`, `15`, `5`).
    #[inline]
    #[must_use]
    pub const fn tick_hz(self) -> u16 {
        match self {
            Self::HeroLod0 => 60,
            Self::NearLod1 => 30,
            Self::CrowdLod2 => 15,
            Self::ImpostorLod3 => 5,
        }
    }

    /// Canonical frame skip interval at `60 Hz` base engine ticks (`1`, `2`, `4`, `12`).
    #[inline]
    #[must_use]
    pub const fn frame_interval(self) -> u64 {
        match self {
            Self::HeroLod0 => 1,
            Self::NearLod1 => 2,
            Self::CrowdLod2 => 4,
            Self::ImpostorLod3 => 12,
        }
    }
}

/// Per-LOD feature culling and tick-rate decision emitted by [`AnimationBudgetAllocator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnimLodCullingFlags {
    pub tick_hz: u16,
    pub frame_interval: u64,
    pub evaluate_pbik: bool,
    pub evaluate_cloth: bool,
    pub evaluate_hair: bool,
    pub evaluate_facial_rig: bool,
    pub use_fourier_gait: bool,
}

/// Significance-scaled animation LOD scheduler and subsystem culling controller.
///
/// Mirrors UE 5.9 `AnimationBudgetAllocator` (`#040`) with fixed `60 / 30 / 15 / 5 Hz`
/// frame throttling and zero-overhead PBIK, cloth, hair, and facial culling gates.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimationBudgetAllocator {
    /// Base engine tick rate in Hz (default `60`).
    pub base_hz: u16,
    /// Maximum LOD tier permitted to evaluate [`FullBodyPbikSolver`] (default `NearLod1`).
    pub pbik_max_lod: AnimLodTier,
    /// Maximum LOD tier permitted to simulate secondary cloth (default `HeroLod0`).
    pub cloth_max_lod: AnimLodTier,
    /// Maximum LOD tier permitted to simulate strand hair (default `HeroLod0`).
    pub hair_max_lod: AnimLodTier,
    /// Maximum LOD tier permitted to evaluate facial RigLogic/visemes (default `NearLod1`).
    pub facial_max_lod: AnimLodTier,
    /// Distance threshold (m) transitioning `HeroLod0` -> `NearLod1`.
    pub near_distance_m: f32,
    /// Distance threshold (m) transitioning `NearLod1` -> `CrowdLod2`.
    pub crowd_distance_m: f32,
    /// Distance threshold (m) transitioning `CrowdLod2` -> `ImpostorLod3`.
    pub impostor_distance_m: f32,
    /// Target CPU animation budget per frame in microseconds.
    pub frame_budget_us: f32,
    /// Dynamic budget pressure multiplier (`> 1.0` tightens distance thresholds).
    pub budget_pressure: f32,
}

impl Default for AnimationBudgetAllocator {
    fn default() -> Self {
        Self {
            base_hz: BASE_ANIM_HZ,
            pbik_max_lod: AnimLodTier::NearLod1,
            cloth_max_lod: AnimLodTier::HeroLod0,
            hair_max_lod: AnimLodTier::HeroLod0,
            facial_max_lod: AnimLodTier::NearLod1,
            near_distance_m: 14.0,
            crowd_distance_m: 38.0,
            impostor_distance_m: 95.0,
            frame_budget_us: 2500.0,
            budget_pressure: 1.0,
        }
    }
}

impl AnimationBudgetAllocator {
    /// Creates a new [`AnimationBudgetAllocator`] with default `60/30/15/5 Hz` throttling.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the frame interval for `lod` (`1`, `2`, `4`, or `12` at `60 Hz` base).
    #[inline]
    #[must_use]
    pub fn frame_interval(&self, lod: AnimLodTier) -> u64 {
        let base = u64::from(self.base_hz.max(1));
        let target = u64::from(lod.tick_hz().max(1));
        (base / target).max(1)
    }

    /// Returns `true` when `lod` should evaluate on `frame_index` (`HeroLod0 = 60 Hz`, `NearLod1 = 30 Hz`, `CrowdLod2 = 15 Hz`, `ImpostorLod3 = 5 Hz`).
    #[inline]
    #[must_use]
    pub fn should_tick(&self, lod: AnimLodTier, frame_index: u64) -> bool {
        frame_index.is_multiple_of(self.frame_interval(lod))
    }

    /// Staggered tick check spreading crowd updates evenly across frames by `actor_slot`.
    #[inline]
    #[must_use]
    pub fn should_tick_staggered(
        &self,
        lod: AnimLodTier,
        frame_index: u64,
        actor_slot: usize,
    ) -> bool {
        frame_index
            .wrapping_add(actor_slot as u64)
            .is_multiple_of(self.frame_interval(lod))
    }

    /// Returns the effective simulation timestep `dt` compensated for `lod` skip intervals.
    #[inline]
    #[must_use]
    pub fn accumulated_dt(&self, lod: AnimLodTier, base_dt: f32) -> f32 {
        let safe_dt = if base_dt.is_finite() {
            base_dt.max(0.0)
        } else {
            0.0
        };
        safe_dt * (self.frame_interval(lod) as f32)
    }

    /// Returns `true` if full-body PBIK should execute at `lod`.
    #[inline]
    #[must_use]
    pub fn allow_pbik(&self, lod: AnimLodTier) -> bool {
        lod <= self.pbik_max_lod
    }

    /// Returns `true` if cloth simulation should execute at `lod`.
    #[inline]
    #[must_use]
    pub fn allow_cloth(&self, lod: AnimLodTier) -> bool {
        lod <= self.cloth_max_lod
    }

    /// Returns `true` if strand hair simulation should execute at `lod`.
    #[inline]
    #[must_use]
    pub fn allow_hair(&self, lod: AnimLodTier) -> bool {
        lod <= self.hair_max_lod
    }

    /// Returns `true` if facial RigLogic / phoneme coarticulation should execute at `lod`.
    #[inline]
    #[must_use]
    pub fn allow_facial_rig(&self, lod: AnimLodTier) -> bool {
        lod <= self.facial_max_lod
    }

    /// Computes complete subsystem culling flags for `lod`.
    #[inline]
    #[must_use]
    pub fn culling_flags(&self, lod: AnimLodTier) -> AnimLodCullingFlags {
        AnimLodCullingFlags {
            tick_hz: lod.tick_hz(),
            frame_interval: self.frame_interval(lod),
            evaluate_pbik: self.allow_pbik(lod),
            evaluate_cloth: self.allow_cloth(lod),
            evaluate_hair: self.allow_hair(lod),
            evaluate_facial_rig: self.allow_facial_rig(lod),
            use_fourier_gait: lod >= AnimLodTier::CrowdLod2,
        }
    }

    /// Computes normalized character significance in `[0.0, 1.0]` from camera distance, visibility, hero flag, and speed.
    #[must_use]
    pub fn compute_significance(
        &self,
        distance_m: f32,
        in_frustum: bool,
        is_hero: bool,
        speed_mps: f32,
    ) -> f32 {
        if is_hero {
            return 1.0;
        }
        let d = if distance_m.is_finite() {
            distance_m.max(0.0)
        } else {
            self.impostor_distance_m * 2.0
        };
        let scale = self.budget_pressure.clamp(0.5, 4.0);
        let max_d = (self.impostor_distance_m / scale).max(1.0);
        let dist_score = 1.0 - (d / max_d).clamp(0.0, 1.0);
        let vis_weight = if in_frustum { 1.0 } else { 0.2 };
        let motion_boost = (speed_mps.max(0.0) / 10.0).clamp(0.0, 0.15);
        ((dist_score * vis_weight) + motion_boost).clamp(0.0, 1.0)
    }

    /// Selects an [`AnimLodTier`] from distance, frustum visibility, hero flag, and current `budget_pressure`.
    #[must_use]
    pub fn select_lod(&self, distance_m: f32, in_frustum: bool, is_hero: bool) -> AnimLodTier {
        if is_hero {
            return AnimLodTier::HeroLod0;
        }
        if !in_frustum {
            return if distance_m > self.crowd_distance_m {
                AnimLodTier::ImpostorLod3
            } else {
                AnimLodTier::CrowdLod2
            };
        }

        let pressure = self.budget_pressure.clamp(0.5, 4.0);
        let effective_dist = distance_m.max(0.0) * pressure;
        if effective_dist < self.near_distance_m {
            AnimLodTier::HeroLod0
        } else if effective_dist < self.crowd_distance_m {
            AnimLodTier::NearLod1
        } else if effective_dist < self.impostor_distance_m {
            AnimLodTier::CrowdLod2
        } else {
            AnimLodTier::ImpostorLod3
        }
    }

    /// Updates `budget_pressure` smoothly from measured frame CPU time (`measured_cost_us`).
    pub fn update_budget_pressure(&mut self, measured_cost_us: f32) {
        if !measured_cost_us.is_finite() || self.frame_budget_us <= 1.0 {
            return;
        }
        let ratio = (measured_cost_us.max(0.0) / self.frame_budget_us).clamp(0.5, 3.0);
        self.budget_pressure = 0.85 * self.budget_pressure + 0.15 * ratio;
    }
}

// ============================================================================
// 4. KoopmanLqrBalance — 6×6 DARE Active-Ragdoll State-Feedback Controller
// ============================================================================

/// High-level balance phase produced by [`KoopmanLqrBalance`], mirroring `euphoria_ragdoll::BalanceState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum KoopmanBalanceStatus {
    #[default]
    Balanced,
    Stumbling,
    Recovering,
    Fallen,
}

/// Output torques and stumble-recovery capture point emitted by [`KoopmanLqrBalance::evaluate_balance`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Default)]
pub struct KoopmanBalanceOutput {
    /// Optimal `6`-DOF feedback torques `[ankle_x, ankle_z, hip_x, hip_z, torso_pitch, torso_roll]`.
    pub torques: [f32; 6],
    /// Combined lateral/sagittal pelvis recovery torque (`N·m`).
    pub pelvis_torque: Vec3,
    /// Upper-body torso attitude recovery torque (`N·m`).
    pub torso_torque: Vec3,
    /// Predicted capture-point recovery foot placement offset relative to support center (`m`).
    pub recovery_step_offset: Vec3,
    /// Classified balance state.
    pub status: KoopmanBalanceStatus,
}

/// Compact `6×6` Koopman-LQR state-feedback active-ragdoll balance controller (`M-017`).
///
/// Maps the 6D balance state `[com_x, com_z, vel_x, vel_z, pitch_err, roll_err]` directly to
/// clamped muscle recovery torques `u = -K * (x - x_ref)` in `36` FMAs (`< 2 µs`/character),
/// solved offline/once via the Discrete Algebraic Riccati Equation (`DARE`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KoopmanLqrBalance {
    /// Optimal `6×6` state-feedback gain matrix `K` (`u = -K * (x - target_state)`).
    pub gain_matrix: [[f32; 6]; 6],
    /// Equilibrium reference state `[com_x, com_z, vel_x, vel_z, pitch_err, roll_err]`.
    pub target_state: [f32; 6],
    /// Clamped peak joint torque (`N·m`), mirroring `euphoria_ragdoll::PdMuscleConfig::max_torque`.
    pub max_torque_nm: f32,
    /// Support polygon radius (`m`) beyond which recovery stepping engages (`euphoria_ragdoll` = `0.25 m`).
    pub support_radius_m: f32,
    /// COM offset (`m`) beyond which character transitions to `Fallen` (`euphoria_ragdoll` = `0.85 m`).
    pub fall_threshold_m: f32,
    /// Nominal COM height (`m`) used for inverted-pendulum capture-point stepping (`0.95 m`).
    pub com_height_m: f32,
}

impl Default for KoopmanLqrBalance {
    fn default() -> Self {
        Self::default_humanoid_lqr()
    }
}

impl KoopmanLqrBalance {
    /// Canonical discrete-time `(A, B)` matrices at `dt = 1/60 s` for a `80 kg`, `0.95 m` bipedal
    /// centroidal inverted pendulum coupled with damped torso pitch/roll attitude.
    #[must_use]
    pub fn canonical_humanoid_dynamics(dt: f32) -> ([[f32; 6]; 6], [[f32; 6]; 6]) {
        let g = 9.81_f32;
        let h = 0.95_f32;
        let mass = 80.0_f32;
        let omega2 = g / h;
        let inv_mh = 1.0 / (mass * h);

        let a = [
            [1.0, 0.0, dt, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, dt, 0.0, 0.0],
            [omega2 * dt, 0.0, 1.0, 0.0, 0.0, 0.5 * g * dt],
            [0.0, omega2 * dt, 0.0, 1.0, 0.5 * g * dt, 0.0],
            [0.0, 0.0, 0.0, 0.2 * dt, 1.0 - 0.5 * dt, 0.0],
            [0.0, 0.0, 0.2 * dt, 0.0, 0.0, 1.0 - 0.5 * dt],
        ];

        let b = [
            [0.0; 6],
            [0.0; 6],
            [inv_mh * dt, 0.0, 0.6 * inv_mh * dt, 0.0, 0.0, 0.0],
            [0.0, inv_mh * dt, 0.0, 0.6 * inv_mh * dt, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, dt / 6.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, dt / 6.0],
        ];

        (a, b)
    }

    /// Builds a stabilizing humanoid [`KoopmanLqrBalance`] by solving the 6×6 DARE at `60 Hz`.
    #[must_use]
    pub fn default_humanoid_lqr() -> Self {
        let (a, b) = Self::canonical_humanoid_dynamics(1.0 / 60.0);
        let q_diag = [1200.0, 1200.0, 80.0, 80.0, 350.0, 350.0];
        let r_diag = [0.02, 0.02, 0.04, 0.04, 0.03, 0.03];
        Self::from_dare(a, b, q_diag, r_diag, 96)
    }

    /// Solves the `6×6` Discrete Algebraic Riccati Equation (`DARE`) via Joseph-stabilized fixed-point iteration.
    #[must_use]
    pub fn from_dare(
        a: [[f32; 6]; 6],
        b: [[f32; 6]; 6],
        q_diag: [f32; 6],
        r_diag: [f32; 6],
        iterations: usize,
    ) -> Self {
        let q = diag6(q_diag);
        let r = diag6(r_diag);
        let mut p = q;
        let mut k = [[0.0_f32; 6]; 6];

        let at = transpose6(&a);
        let bt = transpose6(&b);

        for _ in 0..iterations.max(1) {
            let pb = matmul6(&p, &b);
            let bt_p_b = matmul6(&bt, &pb);
            let s_mat = matadd6(&r, &bt_p_b);
            let s_inv = invert_spd_or_6x6(&s_mat);

            let pa = matmul6(&p, &a);
            let bt_p_a = matmul6(&bt, &pa);
            k = matmul6(&s_inv, &bt_p_a);

            // Joseph stabilized Riccati update: P_next = Q + (A - B*K)^T * P * (A - B*K) + K^T * R * K.
            let bk = matmul6(&b, &k);
            let a_cl = matsub6(&a, &bk);
            let a_cl_t = transpose6(&a_cl);
            let p_acl = matmul6(&p, &a_cl);
            let term1 = matmul6(&a_cl_t, &p_acl);

            let kt = transpose6(&k);
            let rk = matmul6(&r, &k);
            let term2 = matmul6(&kt, &rk);

            let p_next = matadd6(&q, &matadd6(&term1, &term2));
            let diff = max_abs_diff6(&p_next, &p);
            p = symmetrize6(&p_next);
            let _ = at; // Keep transpose helper symmetry explicit.
            if diff < 1e-5 {
                break;
            }
        }

        Self {
            gain_matrix: k,
            target_state: [0.0; 6],
            max_torque_nm: 180.0,
            support_radius_m: 0.25,
            fall_threshold_m: 0.85,
            com_height_m: 0.95,
        }
    }

    /// Evaluates the `6×6` state-feedback control law `u = -K * (state - target_state)` with torque clamping.
    #[inline]
    #[must_use]
    pub fn compute_torques(&self, state: [f32; 6]) -> [f32; 6] {
        if !state.iter().all(|v| v.is_finite()) || !self.max_torque_nm.is_finite() {
            return [0.0; 6];
        }
        let limit = self.max_torque_nm.max(0.0);
        let mut err = [0.0_f32; 6];
        for i in 0..6 {
            err[i] = state[i] - self.target_state[i];
        }

        let mut u = [0.0_f32; 6];
        for (i, row) in self.gain_matrix.iter().enumerate() {
            let mut acc = 0.0_f32;
            for (k_ij, e_j) in row.iter().zip(err.iter()) {
                acc += k_ij * e_j;
            }
            u[i] = (-acc).clamp(-limit, limit);
        }
        u
    }

    /// Evaluates torques, balance status classification, and capture-point stepping offset (`< 2 µs`).
    #[inline]
    #[must_use]
    pub fn evaluate_balance(&self, state: [f32; 6]) -> KoopmanBalanceOutput {
        if !state.iter().all(|v| v.is_finite()) {
            return KoopmanBalanceOutput::default();
        }
        let torques = self.compute_torques(state);
        let com_offset = (state[0] * state[0] + state[1] * state[1]).sqrt();
        let com_speed = (state[2] * state[2] + state[3] * state[3]).sqrt();
        let tilt_mag = (state[4] * state[4] + state[5] * state[5]).sqrt();

        let status = if com_offset > self.fall_threshold_m || tilt_mag > 1.05 {
            KoopmanBalanceStatus::Fallen
        } else if com_offset > self.support_radius_m || com_speed > 0.65 || tilt_mag > 0.28 {
            KoopmanBalanceStatus::Stumbling
        } else if com_offset > 0.05 || com_speed > 0.12 {
            KoopmanBalanceStatus::Recovering
        } else {
            KoopmanBalanceStatus::Balanced
        };

        // Extrapolated capture point: x_icp = x_com + v_com / sqrt(g / h).
        let omega_0 = (9.81_f32 / self.com_height_m.max(0.25)).sqrt();
        let recovery_step_offset = if status == KoopmanBalanceStatus::Stumbling {
            Vec3::new(
                state[0] + state[2] / omega_0,
                0.0,
                state[1] + state[3] / omega_0,
            )
        } else {
            Vec3::ZERO
        };

        KoopmanBalanceOutput {
            torques,
            pelvis_torque: Vec3::new(torques[0] + torques[2], 0.0, torques[1] + torques[3]),
            torso_torque: Vec3::new(torques[4], 0.0, torques[5]),
            recovery_step_offset,
            status,
        }
    }
}

// ============================================================================
// 5. UnifiedAnimRigPipeline — Cache-Coherent SoA Rigging & Animation Pipeline
// ============================================================================

/// Contiguous slice range into [`UnifiedAnimRigPipeline`]'s flat `PgaMotor3D` joint buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct JointSliceRange {
    pub offset: usize,
    pub count: usize,
}

/// Active binding to a [`ContextualAnimScene`] for synchronized multi-actor alignment & IK contacts.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextualActorBinding {
    pub scene_index: usize,
    pub role: ContextualRole,
    pub partner_actor_index: Option<usize>,
    pub elapsed_s: f32,
    pub entry_transform: ContextualTransform,
    pub entry_velocity: Vec3,
}

/// Descriptor for registering a custom articulated actor into [`UnifiedAnimRigPipeline`].
#[derive(Clone, Debug)]
pub struct RigActorDesc {
    pub actor_id: u64,
    pub lod: AnimLodTier,
    pub root_pos: Vec3,
    pub root_rot: Quat,
    pub local_rest_joints: Vec<PgaMotor3D>,
    pub parent_indices: Vec<i32>,
    pub pbik_solver: Option<FullBodyPbikSolver>,
    pub gait_index: usize,
    pub is_hero: bool,
}

/// Per-frame telemetry emitted by [`UnifiedAnimRigPipeline::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PipelineStepStats {
    pub frame_index: u64,
    pub total_actors: usize,
    pub ticked_actors: usize,
    pub skipped_throttled: usize,
    pub pose_search_queries: usize,
    pub fourier_gait_evals: usize,
    pub pbik_solves: usize,
    pub koopman_balance_evals: usize,
    pub contextual_evals: usize,
    pub cloth_active_actors: usize,
    pub hair_active_actors: usize,
}

/// Unified, cache-coherent SoA rigging and animation pipeline.
///
/// Connects:
/// - [`PoseSearchDatabase`] (`crate::ik_motion`)
/// - [`FullBodyPbikSolver`] (`crate::controlrig_deformer`)
/// - [`ContextualAnimScene`] (`crate::metahuman_contextual`)
/// - Flat contiguous [`PgaMotor3D`] local/world joint buffers
/// - [`FourierHermiteGait448`] crowd locomotion synthesizer
/// - [`KoopmanLqrBalance`] active-ragdoll balance feedback
/// - [`AnimationBudgetAllocator`] LOD throttling and culling
#[derive(Clone, Debug)]
pub struct UnifiedAnimRigPipeline {
    /// Motion matching database shared across high-LOD actors.
    pub pose_db: PoseSearchDatabase,
    /// Motion matching cost weights.
    pub motion_weights: MotionCostWeights,
    /// Packed `448`-byte gait library indexed per actor.
    pub gait_library: Vec<FourierHermiteGait448>,
    /// Shared Koopman `6×6` active-ragdoll balance controller.
    pub koopman_lqr: KoopmanLqrBalance,
    /// Significance-scaled LOD tick & subsystem budget allocator.
    pub budget_allocator: AnimationBudgetAllocator,
    /// Global PBIK solver parameters.
    pub pbik_settings: PbikSolverSettings,
    /// Registered multi-actor contextual interaction scenes.
    pub contextual_scenes: Vec<ContextualAnimScene>,
    /// Deterministic global frame counter incremented each [`Self::step`].
    pub frame_index: u64,
    /// When `true`, [`Self::step`] dynamically updates LOD tiers from camera distance/frustum.
    pub auto_classify_lods: bool,

    // --- Actor SoA Columns ---
    pub actor_ids: Vec<u64>,
    pub lods: Vec<AnimLodTier>,
    pub is_hero: Vec<bool>,
    pub in_frustum: Vec<bool>,
    pub distances_to_camera: Vec<f32>,
    pub root_motors: Vec<PgaMotor3D>,
    pub velocities: Vec<Vec3>,
    pub target_velocities: Vec<Vec3>,
    pub gait_phases: Vec<f32>,
    pub terrain_grades: Vec<f32>,
    pub actor_gait_indices: Vec<usize>,
    pub matched_sample_ids: Vec<Option<u32>>,
    pub matched_anim_times: Vec<f32>,
    pub ragdoll_active: Vec<bool>,
    pub balance_states: Vec<[f32; 6]>,
    pub balance_outputs: Vec<KoopmanBalanceOutput>,
    pub joint_ranges: Vec<JointSliceRange>,
    pub active_culling_flags: Vec<AnimLodCullingFlags>,
    pub last_ticked_frames: Vec<u64>,
    pub pbik_solvers: Vec<Option<FullBodyPbikSolver>>,
    pub pbik_effectors: Vec<Vec<PbikEffector>>,
    pub contextual_bindings: Vec<Option<ContextualActorBinding>>,

    // --- Flat Contiguous Joint SoA Buffers ---
    pub rest_local_motors: Vec<PgaMotor3D>,
    pub joint_motors: Vec<PgaMotor3D>,
    pub prev_joint_motors: Vec<PgaMotor3D>,
    pub world_joint_motors: Vec<PgaMotor3D>,
    pub joint_parent_indices: Vec<i32>,
}

impl Default for UnifiedAnimRigPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl UnifiedAnimRigPipeline {
    /// Creates an empty [`UnifiedAnimRigPipeline`] pre-loaded with a default humanoid gait and Koopman LQR solver.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pose_db: PoseSearchDatabase::new(),
            motion_weights: MotionCostWeights::default(),
            gait_library: vec![FourierHermiteGait448::default_humanoid()],
            koopman_lqr: KoopmanLqrBalance::default_humanoid_lqr(),
            budget_allocator: AnimationBudgetAllocator::default(),
            pbik_settings: PbikSolverSettings {
                iterations: 20,
                sub_iterations: 2,
                ..PbikSolverSettings::default()
            },
            contextual_scenes: Vec::new(),
            frame_index: 0,
            auto_classify_lods: false,
            actor_ids: Vec::new(),
            lods: Vec::new(),
            is_hero: Vec::new(),
            in_frustum: Vec::new(),
            distances_to_camera: Vec::new(),
            root_motors: Vec::new(),
            velocities: Vec::new(),
            target_velocities: Vec::new(),
            gait_phases: Vec::new(),
            terrain_grades: Vec::new(),
            actor_gait_indices: Vec::new(),
            matched_sample_ids: Vec::new(),
            matched_anim_times: Vec::new(),
            ragdoll_active: Vec::new(),
            balance_states: Vec::new(),
            balance_outputs: Vec::new(),
            joint_ranges: Vec::new(),
            active_culling_flags: Vec::new(),
            last_ticked_frames: Vec::new(),
            pbik_solvers: Vec::new(),
            pbik_effectors: Vec::new(),
            contextual_bindings: Vec::new(),
            rest_local_motors: Vec::new(),
            joint_motors: Vec::new(),
            prev_joint_motors: Vec::new(),
            world_joint_motors: Vec::new(),
            joint_parent_indices: Vec::new(),
        }
    }

    /// Number of actors registered in the SoA pipeline.
    #[must_use]
    pub fn actor_count(&self) -> usize {
        self.actor_ids.len()
    }

    /// Total number of joint [`PgaMotor3D`] slots across all actors.
    #[must_use]
    pub fn total_joint_count(&self) -> usize {
        self.joint_motors.len()
    }

    /// Registers a custom articulated actor and returns its dense SoA index.
    pub fn add_actor(&mut self, desc: RigActorDesc) -> usize {
        let actor_idx = self.actor_ids.len();
        let count = desc.local_rest_joints.len();
        let offset = self.joint_motors.len();

        self.actor_ids.push(desc.actor_id);
        self.lods.push(desc.lod);
        self.is_hero.push(desc.is_hero);
        self.in_frustum.push(true);
        self.distances_to_camera.push(match desc.lod {
            AnimLodTier::HeroLod0 => 4.0,
            AnimLodTier::NearLod1 => 20.0,
            AnimLodTier::CrowdLod2 => 55.0,
            AnimLodTier::ImpostorLod3 => 120.0,
        });

        let root_motor = PgaMotor3D::from_pos_quat(desc.root_pos, desc.root_rot);
        self.root_motors.push(root_motor);
        self.velocities.push(Vec3::ZERO);
        self.target_velocities.push(Vec3::ZERO);
        self.gait_phases.push(0.0);
        self.terrain_grades.push(0.0);
        let gait_idx = desc
            .gait_index
            .min(self.gait_library.len().saturating_sub(1));
        self.actor_gait_indices.push(gait_idx);
        self.matched_sample_ids.push(None);
        self.matched_anim_times.push(0.0);
        self.ragdoll_active.push(false);
        self.balance_states.push([0.0; 6]);
        self.balance_outputs.push(KoopmanBalanceOutput::default());
        self.joint_ranges.push(JointSliceRange { offset, count });
        self.active_culling_flags
            .push(self.budget_allocator.culling_flags(desc.lod));
        self.last_ticked_frames.push(0);
        self.pbik_solvers.push(desc.pbik_solver);
        self.pbik_effectors.push(Vec::new());
        self.contextual_bindings.push(None);

        for i in 0..count {
            let local = desc.local_rest_joints[i].normalized();
            let parent = desc.parent_indices.get(i).copied().unwrap_or(-1);
            self.rest_local_motors.push(local);
            self.joint_motors.push(local);
            self.prev_joint_motors.push(local);
            self.world_joint_motors.push(local);
            self.joint_parent_indices.push(parent);
        }

        self.compute_actor_world_fk(actor_idx);
        actor_idx
    }

    /// Registers a canonical `16`-bone humanoid actor (with optional [`FullBodyPbikSolver`]) and returns its index.
    pub fn add_humanoid_actor(
        &mut self,
        actor_id: u64,
        lod: AnimLodTier,
        root_pos: Vec3,
        root_rot: Quat,
        with_pbik: bool,
    ) -> usize {
        let rest_locals = canonical_humanoid16_rest_locals();
        let parents = canonical_humanoid16_parents();
        let local_motors: Vec<PgaMotor3D> = rest_locals
            .iter()
            .map(|&p| PgaMotor3D::from_translation(p))
            .collect();

        let pbik_solver = if with_pbik {
            Some(build_canonical_humanoid16_pbik(&rest_locals, &parents))
        } else {
            None
        };

        self.add_actor(RigActorDesc {
            actor_id,
            lod,
            root_pos,
            root_rot,
            local_rest_joints: local_motors,
            parent_indices: parents.to_vec(),
            pbik_solver,
            gait_index: 0,
            is_hero: lod == AnimLodTier::HeroLod0,
        })
    }

    /// Updates an actor's locomotion velocity, target velocity, and ground slope grade.
    pub fn set_actor_motion(
        &mut self,
        actor_idx: usize,
        velocity: Vec3,
        target_velocity: Vec3,
        terrain_grade: f32,
    ) {
        if actor_idx < self.actor_ids.len() {
            self.velocities[actor_idx] = velocity;
            self.target_velocities[actor_idx] = target_velocity;
            self.terrain_grades[actor_idx] = terrain_grade;
        }
    }

    /// Explicitly sets an actor's [`AnimLodTier`] and refreshes its culling flags.
    pub fn set_actor_lod(&mut self, actor_idx: usize, lod: AnimLodTier) {
        if actor_idx < self.actor_ids.len() {
            self.lods[actor_idx] = lod;
            self.active_culling_flags[actor_idx] = self.budget_allocator.culling_flags(lod);
        }
    }

    /// Sets camera visibility & distance and optionally reclassifies LOD via [`AnimationBudgetAllocator`].
    pub fn set_actor_visibility(
        &mut self,
        actor_idx: usize,
        distance_m: f32,
        in_frustum: bool,
        reclassify_lod: bool,
    ) {
        if actor_idx < self.actor_ids.len() {
            self.distances_to_camera[actor_idx] = distance_m;
            self.in_frustum[actor_idx] = in_frustum;
            if reclassify_lod {
                let lod = self.budget_allocator.select_lod(
                    distance_m,
                    in_frustum,
                    self.is_hero[actor_idx],
                );
                self.set_actor_lod(actor_idx, lod);
            }
        }
    }

    /// Sets custom PBIK effectors for `actor_idx`.
    pub fn set_actor_pbik_effectors(&mut self, actor_idx: usize, effectors: Vec<PbikEffector>) {
        if actor_idx < self.actor_ids.len() {
            self.pbik_effectors[actor_idx] = effectors;
        }
    }

    /// Sets active-ragdoll 6D balance state and enables/disables Koopman LQR stabilization.
    pub fn set_actor_balance_state(&mut self, actor_idx: usize, state: [f32; 6], active: bool) {
        if actor_idx < self.actor_ids.len() {
            self.balance_states[actor_idx] = state;
            self.ragdoll_active[actor_idx] = active;
        }
    }

    /// Registers a [`ContextualAnimScene`] and returns its scene index.
    pub fn register_contextual_scene(&mut self, scene: ContextualAnimScene) -> usize {
        let idx = self.contextual_scenes.len();
        self.contextual_scenes.push(scene);
        idx
    }

    /// Binds `actor_idx` to a registered [`ContextualAnimScene`].
    pub fn bind_contextual_scene(
        &mut self,
        actor_idx: usize,
        scene_index: usize,
        role: ContextualRole,
        partner_actor_index: Option<usize>,
    ) {
        if actor_idx >= self.actor_ids.len() || scene_index >= self.contextual_scenes.len() {
            return;
        }
        let (pos, rot) = self.root_motors[actor_idx].to_pos_quat();
        self.contextual_bindings[actor_idx] = Some(ContextualActorBinding {
            scene_index,
            role,
            partner_actor_index,
            elapsed_s: 0.0,
            entry_transform: ContextualTransform {
                position: pos,
                rotation: rot,
            },
            entry_velocity: self.velocities[actor_idx],
        });
    }

    /// Clears an actor's contextual binding.
    pub fn clear_contextual_binding(&mut self, actor_idx: usize) {
        if actor_idx < self.actor_ids.len() {
            self.contextual_bindings[actor_idx] = None;
        }
    }

    /// Advances all eligible actors according to [`AnimationBudgetAllocator`] and returns step statistics.
    pub fn step(&mut self, dt: f32) -> PipelineStepStats {
        let base_dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        let current_frame = self.frame_index;
        let actor_count = self.actor_ids.len();

        let mut stats = PipelineStepStats {
            frame_index: current_frame,
            total_actors: actor_count,
            ..PipelineStepStats::default()
        };

        for actor_idx in 0..actor_count {
            if self.auto_classify_lods {
                let auto_lod = self.budget_allocator.select_lod(
                    self.distances_to_camera[actor_idx],
                    self.in_frustum[actor_idx],
                    self.is_hero[actor_idx],
                );
                self.lods[actor_idx] = auto_lod;
            }

            let lod = self.lods[actor_idx];
            let culling = self.budget_allocator.culling_flags(lod);
            self.active_culling_flags[actor_idx] = culling;

            if !self.budget_allocator.should_tick(lod, current_frame) {
                stats.skipped_throttled += 1;
                continue;
            }

            stats.ticked_actors += 1;
            self.last_ticked_frames[actor_idx] = current_frame;
            if culling.evaluate_cloth {
                stats.cloth_active_actors += 1;
            }
            if culling.evaluate_hair {
                stats.hair_active_actors += 1;
            }

            let eff_dt = self.budget_allocator.accumulated_dt(lod, base_dt);
            let range = self.joint_ranges[actor_idx];
            let base = range.offset;
            let count = range.count;

            // Snapshot previous local motors for smooth ScLERP blending.
            self.prev_joint_motors[base..base + count]
                .copy_from_slice(&self.joint_motors[base..base + count]);

            // 1. Contextual interaction alignment + optional IK contact target injection.
            let mut contextual_ik_contacts = Vec::new();
            let mut root_warped = false;
            if let Some(mut binding) = self.contextual_bindings[actor_idx]
                && let Some(scene) = self.contextual_scenes.get(binding.scene_index)
            {
                binding.elapsed_s = (binding.elapsed_s + eff_dt).min(scene.duration.max(1e-4));
                let (target_tx, target_vel) = if let Some(partner_idx) = binding.partner_actor_index
                    && partner_idx < actor_count
                {
                    let (p_pos, p_rot) = self.root_motors[partner_idx].to_pos_quat();
                    (
                        ContextualTransform {
                            position: p_pos,
                            rotation: p_rot,
                        },
                        self.velocities[partner_idx],
                    )
                } else {
                    (binding.entry_transform, Vec3::ZERO)
                };

                let eval = scene.evaluate_at_time(
                    binding.elapsed_s,
                    binding.entry_transform,
                    binding.entry_velocity,
                    target_tx,
                    target_vel,
                    None,
                );
                stats.contextual_evals += 1;

                if binding.role == ContextualRole::Initiator {
                    self.root_motors[actor_idx] = PgaMotor3D::from_pos_quat(
                        eval.initiator_world.position,
                        eval.initiator_world.rotation,
                    );
                    root_warped = true;
                }

                if culling.evaluate_pbik {
                    for contact in eval.ik_contacts {
                        if contact.source_role == binding.role && contact.alpha > 0.01 {
                            contextual_ik_contacts.push(contact);
                        }
                    }
                }
                self.contextual_bindings[actor_idx] = Some(binding);
            }

            // 2. Locomotion velocity & gait phase integration.
            let vel = self.velocities[actor_idx];
            let speed = vel.length();
            if !root_warped && eff_dt > 0.0 {
                let (mut pos, rot) = self.root_motors[actor_idx].to_pos_quat();
                pos += vel * eff_dt;
                if speed > 0.05 {
                    let yaw = vel.x.atan2(vel.z);
                    let target_rot = Quat::from_rotation_y(yaw);
                    let current_motor = PgaMotor3D::from_pos_quat(pos, rot);
                    let target_motor = PgaMotor3D::from_pos_quat(pos, target_rot);
                    let blend = (8.0 * eff_dt).clamp(0.0, 1.0);
                    self.root_motors[actor_idx] = current_motor.sclerp(&target_motor, blend);
                } else {
                    self.root_motors[actor_idx] = PgaMotor3D::from_pos_quat(pos, rot);
                }
            }

            let stride_omega = if speed > 0.02 {
                (2.2 + 1.55 * speed).min(18.0)
            } else {
                0.0
            };
            self.gait_phases[actor_idx] =
                (self.gait_phases[actor_idx] + eff_dt * stride_omega).rem_euclid(TAU);

            let phase = self.gait_phases[actor_idx];
            let grade = self.terrain_grades[actor_idx];
            let gait_idx = self.actor_gait_indices[actor_idx];

            // 3. Base pose synthesis: CrowdLod2/ImpostorLod3 use zero-clip FourierHermiteGait448,
            //    while HeroLod0/NearLod1 query PoseSearchDatabase and blend via ScLERP.
            if culling.use_fourier_gait {
                stats.fourier_gait_evals += 1;
                self.write_gait_pose(actor_idx, gait_idx, phase, speed, grade, 1.0);
            } else {
                if !self.pose_db.is_empty() {
                    let target_vel = self.target_velocities[actor_idx];
                    let query = MotionQuery {
                        target_velocity: vel,
                        target_trajectory_200ms: target_vel * 0.2,
                        current_left_foot: Vec3::new(-0.12, 0.0, 0.25 * phase.sin()),
                        current_right_foot: Vec3::new(0.12, 0.0, -0.25 * phase.sin()),
                    };
                    stats.pose_search_queries += 1;
                    if let Some((sample, _cost)) =
                        self.pose_db.best_match(&query, &self.motion_weights)
                    {
                        self.matched_sample_ids[actor_idx] = Some(sample.sample_id);
                        self.matched_anim_times[actor_idx] = sample.time;
                    }
                }
                let blend_alpha = (16.0 * eff_dt).clamp(0.25, 1.0);
                self.write_gait_pose(actor_idx, gait_idx, phase, speed, grade, blend_alpha);
            }

            // 4. Active-ragdoll Koopman 6×6 LQR balance feedback.
            if self.ragdoll_active[actor_idx] {
                stats.koopman_balance_evals += 1;
                let balance_out = self
                    .koopman_lqr
                    .evaluate_balance(self.balance_states[actor_idx]);
                self.balance_outputs[actor_idx] = balance_out;

                if balance_out.status != crate::persona_anim_rig::KoopmanBalanceStatus::Fallen
                    && count >= 2
                {
                    let pitch_comp = (balance_out.torques[4] * 0.0025).clamp(-0.35, 0.35);
                    let roll_comp = (balance_out.torques[5] * 0.0025).clamp(-0.35, 0.35);
                    let lean_motor = PgaMotor3D::from_pos_quat(
                        Vec3::ZERO,
                        Quat::from_euler(bevy_math::EulerRot::XYZ, pitch_comp, 0.0, roll_comp),
                    );
                    self.joint_motors[base + 1] = self.joint_motors[base + 1]
                        .compose(&lean_motor)
                        .normalized();
                }
            }

            // 5. Propagate world transforms in PGA motor space before optional PBIK refinement.
            self.compute_actor_world_fk(actor_idx);

            // 6. Full-body XPBD PBIK solve when permitted by budget allocator.
            if culling.evaluate_pbik {
                let mut combined_effectors = self.pbik_effectors[actor_idx].clone();
                if !contextual_ik_contacts.is_empty()
                    && let Some(solver) = &self.pbik_solvers[actor_idx]
                {
                    for contact in contextual_ik_contacts {
                        if let Some(bone_idx) = solver.find_bone(&contact.goal_name) {
                            let mut eff = PbikEffector::with_transform(
                                bone_idx,
                                contact.world_transform.position,
                                contact.world_transform.rotation,
                            );
                            eff.position_alpha = contact.alpha;
                            eff.rotation_alpha = contact.alpha;
                            combined_effectors.push(eff);
                        }
                    }
                }

                if !combined_effectors.is_empty()
                    && let Some(solver) = self.pbik_solvers[actor_idx].as_mut()
                {
                    let bone_n = solver.bone_count().min(count);
                    for j in 0..bone_n {
                        let (w_pos, w_rot) = self.world_joint_motors[base + j].to_pos_quat();
                        solver.set_bone_input_pose(j, w_pos, w_rot);
                    }
                    let solved = solver.solve(&combined_effectors, &self.pbik_settings);
                    stats.pbik_solves += 1;

                    let root_inv = self.root_motors[actor_idx].reversed();
                    for (j, out_bone) in solved.iter().take(count).enumerate() {
                        let world_m = PgaMotor3D::from_pos_quat(
                            out_bone.world_position,
                            out_bone.world_rotation,
                        );
                        self.world_joint_motors[base + j] = world_m;
                        self.joint_motors[base + j] = if self.joint_parent_indices[base + j] < 0 {
                            root_inv.compose(&world_m).normalized()
                        } else {
                            PgaMotor3D::from_pos_quat(
                                out_bone.local_position,
                                out_bone.local_rotation,
                            )
                        };
                    }
                }
            }
        }

        self.frame_index += 1;
        stats
    }

    fn write_gait_pose(
        &mut self,
        actor_idx: usize,
        gait_idx: usize,
        phase: f32,
        speed: f32,
        grade: f32,
        blend_alpha: f32,
    ) {
        let range = self.joint_ranges[actor_idx];
        let base = range.offset;
        let count = range.count;
        let gait = self.gait_library[gait_idx];

        if count == HUMANOID_RIG_BONE_COUNT {
            let mut rest_pos = [Vec3::ZERO; HUMANOID_RIG_BONE_COUNT];
            for (j, slot) in rest_pos.iter_mut().enumerate() {
                let (p, _) = self.rest_local_motors[base + j].to_pos_quat();
                *slot = p;
            }
            let target_locals = gait.synthesize_humanoid16_locals(phase, speed, grade, &rest_pos);
            for (j, target_m) in target_locals.iter().enumerate() {
                self.joint_motors[base + j] = if blend_alpha >= 0.999 {
                    *target_m
                } else {
                    self.prev_joint_motors[base + j].sclerp(target_m, blend_alpha)
                };
            }
        } else {
            let motors7 = gait.synthesize_motors(phase, speed, grade);
            for j in 0..count {
                let rest = self.rest_local_motors[base + j];
                let delta = motors7[j % FOURIER_LIMB_COUNT];
                let target_m = rest.compose(&delta).normalized();
                self.joint_motors[base + j] = if blend_alpha >= 0.999 {
                    target_m
                } else {
                    self.prev_joint_motors[base + j].sclerp(&target_m, blend_alpha)
                };
            }
        }
    }

    fn compute_actor_world_fk(&mut self, actor_idx: usize) {
        let range = self.joint_ranges[actor_idx];
        let base = range.offset;
        let root = self.root_motors[actor_idx];

        for j in 0..range.count {
            let idx = base + j;
            let parent = self.joint_parent_indices[idx];
            let local = self.joint_motors[idx];
            let world = if parent >= 0 && (parent as usize) < j {
                self.world_joint_motors[base + (parent as usize)].compose(&local)
            } else {
                root.compose(&local)
            };
            self.world_joint_motors[idx] = world.normalized();
        }
    }

    /// Returns the root [`PgaMotor3D`] for `actor_idx`.
    #[must_use]
    pub fn actor_root_motor(&self, actor_idx: usize) -> Option<PgaMotor3D> {
        self.root_motors.get(actor_idx).copied()
    }

    /// Returns the contiguous local [`PgaMotor3D`] joint slice for `actor_idx`.
    #[must_use]
    pub fn actor_local_joints(&self, actor_idx: usize) -> &[PgaMotor3D] {
        if let Some(r) = self.joint_ranges.get(actor_idx) {
            &self.joint_motors[r.offset..r.offset + r.count]
        } else {
            &[]
        }
    }

    /// Returns the contiguous world-space [`PgaMotor3D`] joint slice for `actor_idx`.
    #[must_use]
    pub fn actor_world_joints(&self, actor_idx: usize) -> &[PgaMotor3D] {
        if let Some(r) = self.joint_ranges.get(actor_idx) {
            &self.world_joint_motors[r.offset..r.offset + r.count]
        } else {
            &[]
        }
    }

    /// Exports `Mat4` skinning transforms for `actor_idx` directly from the world `PgaMotor3D` buffer.
    pub fn export_actor_skin_matrices(&self, actor_idx: usize, out: &mut Vec<Mat4>) {
        out.clear();
        let joints = self.actor_world_joints(actor_idx);
        out.reserve(joints.len());
        for m in joints {
            out.push(m.to_mat4());
        }
    }

    /// Triggers a `C1` velocity-continuous [`FullBodyPgaInertializer`] transition for `actor_idx`
    /// using its current and previous local [`PgaMotor3D`] joint buffers.
    pub fn trigger_actor_inertial_transition(
        &self,
        actor_idx: usize,
        inertializer: &mut FullBodyPgaInertializer,
        target_locals: &[PgaMotor3D],
        dt: f32,
        duration: f32,
    ) {
        let Some(range) = self.joint_ranges.get(actor_idx) else {
            return;
        };
        let end = range.offset + range.count;
        inertializer.trigger_transition(
            &self.joint_motors[range.offset..end],
            &self.prev_joint_motors[range.offset..end],
            target_locals,
            dt,
            duration,
        );
    }

    /// Evaluates `inertializer` against `target_locals` directly into `actor_idx`'s local joint slice
    /// with zero heap allocations and refreshes world-space FK motors.
    pub fn apply_actor_inertializer(
        &mut self,
        actor_idx: usize,
        inertializer: &mut FullBodyPgaInertializer,
        target_locals: &[PgaMotor3D],
        dt: f32,
    ) {
        let Some(range) = self.joint_ranges.get(actor_idx).copied() else {
            return;
        };
        let end = range.offset + range.count;
        inertializer.evaluate_into(target_locals, dt, &mut self.joint_motors[range.offset..end]);
        self.compute_actor_world_fk(actor_idx);
    }

    /// Applies per-limb [`CombatPartialPhysicsBlender`] over `actor_idx`'s kinematic local joints
    /// and refreshes world-space FK motors.
    pub fn apply_actor_partial_physics_blend(
        &mut self,
        actor_idx: usize,
        blender: &mut CombatPartialPhysicsBlender,
        physics_locals: &[PgaMotor3D],
        dt: f32,
    ) {
        let Some(range) = self.joint_ranges.get(actor_idx).copied() else {
            return;
        };
        let end = range.offset + range.count;
        if range.count <= 64 {
            let mut scratch = [PgaMotor3D::IDENTITY; 64];
            scratch[..range.count].copy_from_slice(&self.joint_motors[range.offset..end]);
            blender.blend_kinematic_and_physics(
                &scratch[..range.count],
                physics_locals,
                dt,
                &mut self.joint_motors[range.offset..end],
            );
        } else {
            let scratch = self.joint_motors[range.offset..end].to_vec();
            blender.blend_kinematic_and_physics(
                &scratch,
                physics_locals,
                dt,
                &mut self.joint_motors[range.offset..end],
            );
        }
        self.compute_actor_world_fk(actor_idx);
    }

    /// Composes procedural [`AirbornePoseOutput`] humanoid-16 deltas onto `actor_idx`'s local joints
    /// and refreshes world-space FK motors.
    pub fn apply_actor_airborne_deltas(&mut self, actor_idx: usize, airborne: &AirbornePoseOutput) {
        let Some(range) = self.joint_ranges.get(actor_idx).copied() else {
            return;
        };
        let n = range.count.min(HUMANOID_RIG_BONE_COUNT);
        for j in 0..n {
            let idx = range.offset + j;
            self.joint_motors[idx] = self.joint_motors[idx]
                .compose(&airborne.joint_deltas_humanoid16[j])
                .normalized();
        }
        self.compute_actor_world_fk(actor_idx);
    }

    /// Computes a deterministic 64-bit FNV-1a digest over all pipeline actor and joint states.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = DeterministicStateHasher::new();
        h.write_u64(self.frame_index);
        h.write_u64(self.actor_ids.len() as u64);

        for i in 0..self.actor_ids.len() {
            h.write_u64(self.actor_ids[i]);
            h.write_u64(self.lods[i] as u64);
            hash_motor(&mut h, &self.root_motors[i]);
            h.write_f64(f64::from(self.gait_phases[i]));
            h.write_u64(self.matched_sample_ids[i].map_or(u64::MAX, u64::from));
            for &t in &self.balance_outputs[i].torques {
                h.write_f64(f64::from(t));
            }
        }
        for m in &self.world_joint_motors {
            hash_motor(&mut h, m);
        }
        h.finish()
    }
}

fn hash_motor(h: &mut DeterministicStateHasher, m: &PgaMotor3D) {
    for &v in m.real.iter().chain(m.dual.iter()) {
        h.write_f64(f64::from(v));
    }
}

// ============================================================================
// Internal Helpers: Canonical Humanoid-16 Skeleton & 6×6 Riccati Linear Algebra
// ============================================================================

const fn canonical_humanoid16_parents() -> [i32; HUMANOID_RIG_BONE_COUNT] {
    [
        -1, // 0: Pelvis
        0,  // 1: Spine
        1,  // 2: Chest
        2,  // 3: Head
        2,  // 4: LeftUpperArm
        4,  // 5: LeftForearm
        5,  // 6: LeftHand
        2,  // 7: RightUpperArm
        7,  // 8: RightForearm
        8,  // 9: RightHand
        0,  // 10: LeftThigh
        10, // 11: LeftShin
        11, // 12: LeftFoot
        0,  // 13: RightThigh
        13, // 14: RightShin
        14, // 15: RightFoot
    ]
}

const fn canonical_humanoid16_rest_locals() -> [Vec3; HUMANOID_RIG_BONE_COUNT] {
    [
        Vec3::new(0.0, 0.95, 0.0),    // 0: Pelvis
        Vec3::new(0.0, 0.20, 0.0),    // 1: Spine
        Vec3::new(0.0, 0.23, 0.0),    // 2: Chest
        Vec3::new(0.0, 0.28, 0.0),    // 3: Head
        Vec3::new(-0.20, 0.04, 0.0),  // 4: LeftUpperArm
        Vec3::new(-0.26, 0.0, 0.0),   // 5: LeftForearm
        Vec3::new(-0.24, 0.0, 0.0),   // 6: LeftHand
        Vec3::new(0.20, 0.04, 0.0),   // 7: RightUpperArm
        Vec3::new(0.26, 0.0, 0.0),    // 8: RightForearm
        Vec3::new(0.24, 0.0, 0.0),    // 9: RightHand
        Vec3::new(-0.12, -0.05, 0.0), // 10: LeftThigh
        Vec3::new(0.0, -0.42, 0.0),   // 11: LeftShin
        Vec3::new(0.0, -0.43, 0.0),   // 12: LeftFoot
        Vec3::new(0.12, -0.05, 0.0),  // 13: RightThigh
        Vec3::new(0.0, -0.42, 0.0),   // 14: RightShin
        Vec3::new(0.0, -0.43, 0.0),   // 15: RightFoot
    ]
}

fn build_canonical_humanoid16_pbik(
    rest_locals: &[Vec3; HUMANOID_RIG_BONE_COUNT],
    parents: &[i32; HUMANOID_RIG_BONE_COUNT],
) -> FullBodyPbikSolver {
    const NAMES: [&str; HUMANOID_RIG_BONE_COUNT] = [
        "Pelvis",
        "Spine",
        "Chest",
        "Head",
        "LeftUpperArm",
        "LeftForearm",
        "LeftHand",
        "RightUpperArm",
        "RightForearm",
        "RightHand",
        "LeftThigh",
        "LeftShin",
        "LeftFoot",
        "RightThigh",
        "RightShin",
        "RightFoot",
    ];

    let mut world_pos = [Vec3::ZERO; HUMANOID_RIG_BONE_COUNT];
    let mut solver = FullBodyPbikSolver::new();

    for i in 0..HUMANOID_RIG_BONE_COUNT {
        let p_opt = if parents[i] >= 0 {
            Some(parents[i] as usize)
        } else {
            None
        };
        world_pos[i] = match p_opt {
            Some(p) => world_pos[p] + rest_locals[i],
            None => rest_locals[i],
        };
        solver.add_bone(NAMES[i], p_opt, world_pos[i], Quat::IDENTITY);
    }

    solver.set_joint_setting(
        0,
        PbikJointSetting {
            rotation_stiffness: 0.75,
            ..Default::default()
        },
    );
    solver.set_joint_setting(
        2,
        PbikJointSetting {
            rotation_stiffness: 0.65,
            ..Default::default()
        },
    );

    let knee = PbikJointSetting {
        limit: PbikJointLimit::Hinge {
            axis: Vec3::X,
            min_rad: 0.0,
            max_rad: 2.35,
        },
        preferred_angles: Vec3::new(0.25, 0.0, 0.0),
        use_preferred_angles: true,
        ..Default::default()
    };
    solver.set_joint_setting(11, knee);
    solver.set_joint_setting(14, knee);

    let elbow = PbikJointSetting {
        limit: PbikJointLimit::Hinge {
            axis: Vec3::Y,
            min_rad: -2.2,
            max_rad: 0.0,
        },
        preferred_angles: Vec3::new(0.0, -0.25, 0.0),
        use_preferred_angles: true,
        ..Default::default()
    };
    solver.set_joint_setting(5, elbow);
    solver.set_joint_setting(8, elbow);

    solver
}

fn diag6(d: [f32; 6]) -> [[f32; 6]; 6] {
    let mut m = [[0.0_f32; 6]; 6];
    for (i, &val) in d.iter().enumerate() {
        m[i][i] = val;
    }
    m
}

fn transpose6(a: &[[f32; 6]; 6]) -> [[f32; 6]; 6] {
    let mut out = [[0.0_f32; 6]; 6];
    for (i, row) in a.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            out[j][i] = val;
        }
    }
    out
}

fn matmul6(a: &[[f32; 6]; 6], b: &[[f32; 6]; 6]) -> [[f32; 6]; 6] {
    let mut out = [[0.0_f32; 6]; 6];
    for i in 0..6 {
        for k in 0..6 {
            let aik = a[i][k];
            for j in 0..6 {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

fn matadd6(a: &[[f32; 6]; 6], b: &[[f32; 6]; 6]) -> [[f32; 6]; 6] {
    let mut out = [[0.0_f32; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = a[i][j] + b[i][j];
        }
    }
    out
}

fn matsub6(a: &[[f32; 6]; 6], b: &[[f32; 6]; 6]) -> [[f32; 6]; 6] {
    let mut out = [[0.0_f32; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = a[i][j] - b[i][j];
        }
    }
    out
}

fn symmetrize6(a: &[[f32; 6]; 6]) -> [[f32; 6]; 6] {
    let mut out = [[0.0_f32; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = 0.5 * (a[i][j] + a[j][i]);
        }
    }
    out
}

fn max_abs_diff6(a: &[[f32; 6]; 6], b: &[[f32; 6]; 6]) -> f32 {
    let mut max_d = 0.0_f32;
    for i in 0..6 {
        for j in 0..6 {
            let d = (a[i][j] - b[i][j]).abs();
            if d > max_d {
                max_d = d;
            }
        }
    }
    max_d
}

fn invert_spd_or_6x6(m: &[[f32; 6]; 6]) -> [[f32; 6]; 6] {
    let mut aug = [[0.0_f32; 12]; 6];
    for i in 0..6 {
        for j in 0..6 {
            aug[i][j] = m[i][j];
        }
        aug[i][6 + i] = 1.0;
    }

    for col in 0..6 {
        let mut pivot_row = col;
        let mut pivot_val = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > pivot_val {
                pivot_val = v;
                pivot_row = r;
            }
        }
        if pivot_val < 1e-12 {
            return diag6([1.0; 6]);
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }

        let inv_diag = 1.0 / aug[col][col];
        for val in &mut aug[col] {
            *val *= inv_diag;
        }
        for r in 0..6 {
            if r != col {
                let factor = aug[r][col];
                if factor != 0.0 {
                    let pivot_slice = aug[col];
                    for (dst, &src) in aug[r].iter_mut().zip(pivot_slice.iter()) {
                        *dst -= factor * src;
                    }
                }
            }
        }
    }

    let mut inv = [[0.0_f32; 6]; 6];
    for (i, row) in aug.iter().enumerate() {
        inv[i].copy_from_slice(&row[6..12]);
    }
    inv
}

// ============================================================================
// 6. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ik_motion::MotionSample;
    use crate::metahuman_contextual::{
        ContextualSelectionCriterion, ContextualWarpTrack, IkContactTarget,
    };
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn pga_motor3d_and_fourier_gait448_exact_byte_sizes() {
        assert_eq!(std::mem::size_of::<PgaMotor3D>(), 32);
        assert_eq!(std::mem::size_of::<FourierHermiteGait448>(), 448);

        let zero_motor: PgaMotor3D = bytemuck::Zeroable::zeroed();
        assert_eq!(zero_motor.normalized(), PgaMotor3D::IDENTITY);

        let gait = FourierHermiteGait448::default_humanoid();
        let raw_bytes: &[u8] = bytemuck::bytes_of(&gait);
        assert_eq!(raw_bytes.len(), 448);
    }

    #[test]
    fn pga_motor3d_from_pos_quat_to_mat4_compose_and_sclerp_accuracy() {
        let pos_a = Vec3::new(1.5, -0.75, 2.25);
        let rot_a = Quat::from_axis_angle(Vec3::new(0.4, 1.0, -0.3).normalize(), 0.85);
        let motor_a = PgaMotor3D::from_pos_quat(pos_a, rot_a);

        assert!(motor_a.study_residual().abs() < 1e-6);

        let (rec_pos, rec_rot) = motor_a.to_pos_quat();
        assert!(rec_pos.distance(pos_a) < 1e-5, "rec_pos={rec_pos:?}");
        assert!(rec_rot.dot(rot_a).abs() > 1.0 - 1e-6);

        let mat_motor = motor_a.to_mat4();
        let mat_ref = Mat4::from_rotation_translation(rot_a, pos_a);
        for c in 0..4 {
            assert!(
                mat_motor.col(c).distance(mat_ref.col(c)) < 1e-5,
                "col {c} mismatch: motor={:?}, ref={:?}",
                mat_motor.col(c),
                mat_ref.col(c)
            );
        }

        // Composition matches Mat4 * Mat4 and Quat/Vec3 reference.
        let pos_b = Vec3::new(-2.0, 1.25, 0.5);
        let rot_b = Quat::from_rotation_y(-1.1);
        let motor_b = PgaMotor3D::from_pos_quat(pos_b, rot_b);
        let composed = motor_a.compose(&motor_b);
        let pt = Vec3::new(0.7, -1.2, 3.4);
        let p_pga = composed.transform_point(pt);
        let p_mat = (mat_ref * Mat4::from_rotation_translation(rot_b, pos_b)).transform_point3(pt);
        assert!(p_pga.distance(p_mat) < 1e-4, "pga={p_pga:?}, mat={p_mat:?}");

        // ScLERP endpoints and exact helical screw preservation around off-origin axis (3, y, 0).
        let center = Vec3::new(3.0, 0.0, 0.0);
        let screw_end = PgaMotor3D::from_translation(center + Vec3::new(0.0, 2.0, 0.0))
            .compose(&PgaMotor3D::from_axis_angle(Vec3::Y, FRAC_PI_2))
            .compose(&PgaMotor3D::from_translation(-center));

        let mid = PgaMotor3D::IDENTITY.sclerp(&screw_end, 0.5);
        assert!(mid.study_residual().abs() < 1e-5);
        let p_mid = mid.transform_point(Vec3::ZERO);
        let radial_xz = ((p_mid.x - 3.0).powi(2) + p_mid.z.powi(2)).sqrt();
        assert!(
            (radial_xz - 3.0).abs() < 1e-4,
            "sclerp must preserve exact screw radius 3.0, got {radial_xz}"
        );
        assert!((p_mid.y - 1.0).abs() < 1e-4);

        // Antipodal hemisphere robustness in ScLERP.
        let end_neg = screw_end.negated();
        let mid_neg = PgaMotor3D::IDENTITY.sclerp(&end_neg, 0.5);
        assert!(mid_neg.transform_point(Vec3::ZERO).distance(p_mid) < 1e-4);
    }

    #[test]
    fn fourier_hermite_gait_periodicity_contralateral_symmetry_and_4wide_batch() {
        let gait = FourierHermiteGait448::default_humanoid();
        assert!((gait.eval_limb(GaitLimb::LeftLeg, 0.3, 0.0, 0.0)).abs() < 1e-6);

        let a0 = gait.eval_limb(GaitLimb::LeftLeg, 0.75, 2.5, 0.1);
        let a_tau = gait.eval_limb(GaitLimb::LeftLeg, 0.75 + TAU, 2.5, 0.1);
        assert!((a0 - a_tau).abs() < 1e-5, "a0={a0}, a_tau={a_tau}");

        // LeftLeg(phase) == RightLeg(phase + PI) for symmetric gait.
        let right_half_shifted = gait.eval_limb(GaitLimb::RightLeg, 0.75 + PI, 2.5, 0.1);
        assert!((a0 - right_half_shifted).abs() < 1e-5);

        let phases = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
        let mut out = [0.0_f32; 6];
        gait.batch_eval_phases_4wide(GaitLimb::LeftArm, &phases, 3.2, 0.0, &mut out);
        for (p, o) in phases.iter().zip(out.iter()) {
            let scalar = gait.eval_limb(GaitLimb::LeftArm, *p, 3.2, 0.0);
            assert!((*o - scalar).abs() < 1e-6);
        }
    }

    #[test]
    fn animation_budget_allocator_throttling_rates_and_culling_flags() {
        let alloc = AnimationBudgetAllocator::default();
        assert_eq!(AnimLodTier::HeroLod0.tick_hz(), 60);
        assert_eq!(AnimLodTier::NearLod1.tick_hz(), 30);
        assert_eq!(AnimLodTier::CrowdLod2.tick_hz(), 15);
        assert_eq!(AnimLodTier::ImpostorLod3.tick_hz(), 5);

        let mut counts = [0_usize; 4];
        for frame in 0..60_u64 {
            if alloc.should_tick(AnimLodTier::HeroLod0, frame) {
                counts[0] += 1;
            }
            if alloc.should_tick(AnimLodTier::NearLod1, frame) {
                counts[1] += 1;
            }
            if alloc.should_tick(AnimLodTier::CrowdLod2, frame) {
                counts[2] += 1;
            }
            if alloc.should_tick(AnimLodTier::ImpostorLod3, frame) {
                counts[3] += 1;
            }
        }
        assert_eq!(counts, [60, 30, 15, 5]);

        let f0 = alloc.culling_flags(AnimLodTier::HeroLod0);
        assert!(f0.evaluate_pbik && f0.evaluate_cloth && f0.evaluate_hair && !f0.use_fourier_gait);

        let f1 = alloc.culling_flags(AnimLodTier::NearLod1);
        assert!(
            f1.evaluate_pbik && !f1.evaluate_cloth && !f1.evaluate_hair && !f1.use_fourier_gait
        );

        let f2 = alloc.culling_flags(AnimLodTier::CrowdLod2);
        assert!(
            !f2.evaluate_pbik && !f2.evaluate_cloth && !f2.evaluate_hair && f2.use_fourier_gait
        );

        let f3 = alloc.culling_flags(AnimLodTier::ImpostorLod3);
        assert!(
            !f3.evaluate_pbik && !f3.evaluate_cloth && !f3.evaluate_hair && f3.use_fourier_gait
        );
    }

    #[test]
    fn koopman_lqr_balance_stabilizes_centroidal_perturbation() {
        let lqr = KoopmanLqrBalance::default_humanoid_lqr();
        let (a, b) = KoopmanLqrBalance::canonical_humanoid_dynamics(1.0 / 60.0);

        let mut x = [0.16_f32, -0.12, 0.35, -0.25, 0.14, -0.10];
        let initial_norm: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();

        let out0 = lqr.evaluate_balance(x);
        assert!(out0.torques.iter().all(|v| v.is_finite()));

        for _ in 0..180 {
            let u = lqr.compute_torques(x);
            let mut x_next = [0.0_f32; 6];
            for i in 0..6 {
                for j in 0..6 {
                    x_next[i] += a[i][j] * x[j] + b[i][j] * u[j];
                }
            }
            x = x_next;
        }
        let final_norm: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            final_norm < initial_norm * 0.1,
            "LQR failed to stabilize: initial={initial_norm}, final={final_norm}"
        );

        // NaN safety check.
        let nan_out = lqr.evaluate_balance([f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(nan_out.torques, [0.0; 6]);
    }

    #[test]
    fn unified_anim_rig_pipeline_deterministic_step_and_subsystem_integration() {
        let build_pipeline = || {
            let mut pipe = UnifiedAnimRigPipeline::new();

            // Register Motion Matching samples.
            pipe.pose_db.add_sample(MotionSample {
                sample_id: 101,
                anim_id: "WalkFwd".into(),
                time: 0.25,
                velocity: Vec3::new(0.0, 0.0, 1.5),
                future_trajectory_200ms: Vec3::new(0.0, 0.0, 0.30),
                left_foot_offset: Vec3::new(-0.12, 0.0, 0.15),
                right_foot_offset: Vec3::new(0.12, 0.0, -0.15),
            });
            pipe.pose_db.add_sample(MotionSample {
                sample_id: 202,
                anim_id: "RunFwd".into(),
                time: 0.60,
                velocity: Vec3::new(0.0, 0.0, 4.5),
                future_trajectory_200ms: Vec3::new(0.0, 0.0, 0.90),
                left_foot_offset: Vec3::new(-0.12, 0.0, 0.35),
                right_foot_offset: Vec3::new(0.12, 0.0, -0.35),
            });

            // Register a ContextualAnimScene driving a hand IK contact onto Target.
            let scene_idx = pipe.register_contextual_scene(ContextualAnimScene {
                name: "HandshakeSync".into(),
                interaction_tag: "interact.greet".into(),
                duration: 1.0,
                roles: vec![ContextualRole::Initiator, ContextualRole::Target],
                criterion: ContextualSelectionCriterion::default(),
                warp_track: ContextualWarpTrack {
                    warp_start_time: 0.0,
                    sync_time: 0.5,
                    sync_offset_in_target_space: ContextualTransform::from_pos_yaw(
                        Vec3::new(0.0, 0.0, 1.0),
                        PI,
                    ),
                    entry_tangent_scale: 0.5,
                    sync_approach_velocity_local: Vec3::ZERO,
                },
                prop_sync_local: None,
                ik_contacts: vec![IkContactTarget {
                    goal_name: "RightHand".into(),
                    source_role: ContextualRole::Initiator,
                    target_role: ContextualRole::Target,
                    target_socket_local: ContextualTransform::from_pos_yaw(
                        Vec3::new(-0.2, 1.2, 0.45),
                        0.0,
                    ),
                    start_time: 0.2,
                    end_time: 0.9,
                    blend_in_s: 0.1,
                    blend_out_s: 0.1,
                }],
            });

            // Actor 0: HeroLod0 with PBIK + Contextual binding + Koopman active-ragdoll balance.
            let hero = pipe.add_humanoid_actor(
                1,
                AnimLodTier::HeroLod0,
                Vec3::new(0.0, 0.0, -1.6),
                Quat::IDENTITY,
                true,
            );
            // Actor 1: NearLod1 partner target.
            let near = pipe.add_humanoid_actor(
                2,
                AnimLodTier::NearLod1,
                Vec3::new(0.0, 0.0, 0.0),
                Quat::IDENTITY,
                true,
            );
            // Actor 2: CrowdLod2 using FourierHermiteGait448 at 15 Hz.
            let crowd = pipe.add_humanoid_actor(
                3,
                AnimLodTier::CrowdLod2,
                Vec3::new(25.0, 0.0, 10.0),
                Quat::IDENTITY,
                false,
            );
            // Actor 3: ImpostorLod3 using FourierHermiteGait448 at 5 Hz.
            let impostor = pipe.add_humanoid_actor(
                4,
                AnimLodTier::ImpostorLod3,
                Vec3::new(90.0, 0.0, 30.0),
                Quat::IDENTITY,
                false,
            );

            pipe.set_actor_motion(
                hero,
                Vec3::new(0.0, 0.0, 1.6),
                Vec3::new(0.0, 0.0, 1.6),
                0.0,
            );
            pipe.set_actor_balance_state(hero, [0.08, -0.04, 0.15, -0.1, 0.05, -0.03], true);
            pipe.bind_contextual_scene(hero, scene_idx, ContextualRole::Initiator, Some(near));
            pipe.set_actor_motion(
                crowd,
                Vec3::new(0.0, 0.0, 3.2),
                Vec3::new(0.0, 0.0, 3.2),
                0.05,
            );
            pipe.set_actor_motion(
                impostor,
                Vec3::new(1.4, 0.0, 0.0),
                Vec3::new(1.4, 0.0, 0.0),
                0.0,
            );

            pipe
        };

        let mut p1 = build_pipeline();
        let mut p2 = build_pipeline();

        let mut total_hero_ticks = 0_usize;
        let mut total_pbik = 0_usize;
        let mut total_fourier = 0_usize;
        let mut total_pose_queries = 0_usize;
        let mut total_contextual = 0_usize;

        for _ in 0..60 {
            let s1 = p1.step(1.0 / 60.0);
            let s2 = p2.step(1.0 / 60.0);
            assert_eq!(s1, s2);
            total_hero_ticks += s1.ticked_actors;
            total_pbik += s1.pbik_solves;
            total_fourier += s1.fourier_gait_evals;
            total_pose_queries += s1.pose_search_queries;
            total_contextual += s1.contextual_evals;
        }

        // Exact tick counts across 60 frames: Hero(60) + Near(30) + Crowd(15) + Impostor(5) = 110.
        assert_eq!(total_hero_ticks, 110);
        // Crowd(15) + Impostor(5) = 20 FourierHermite evaluations.
        assert_eq!(total_fourier, 20);
        // Hero(60) + Near(30) = 90 PoseSearch queries.
        assert_eq!(total_pose_queries, 90);
        // Contextual scene bound on Hero ticks every hero frame (60).
        assert_eq!(total_contextual, 60);
        // PBIK executes during the contextual IK contact window [0.2s, 0.9s] on Hero.
        assert!(total_pbik >= 30);

        // Bit-exact deterministic replay digest across independent pipelines.
        assert_eq!(p1.state_digest(), p2.state_digest());

        // Hero matched WalkFwd sample (101) and exported valid 16 skin matrices.
        assert_eq!(p1.matched_sample_ids[0], Some(101));
        let mut skin_mats = Vec::new();
        p1.export_actor_skin_matrices(0, &mut skin_mats);
        assert_eq!(skin_mats.len(), HUMANOID_RIG_BONE_COUNT);
        assert!(skin_mats.iter().all(|m| m.is_finite()));

        // Verify all world joint motors stay on the Study manifold.
        for m in &p1.world_joint_motors {
            assert!(m.study_residual().abs() < 1e-4);
        }
    }
}
