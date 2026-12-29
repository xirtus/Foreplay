// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Unified zero-alloc pose carrier shared by every Instinct FLOW source,
//! masked layer, inertializer, and crowd backend.

use bevy_math::{Quat, Vec3};

/// Upper bound for stack-allocated zero-alloc poses (covers all Foreplay biped/quadruped rigs).
pub const MAX_JOINTS: usize = 64;

/// Compact bitflags for ground, blade, prop, and surface contacts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ContactFlags(pub u16);

impl ContactFlags {
    pub const NONE: Self = Self(0);
    pub const LEFT_FOOT: Self = Self(1 << 0);
    pub const RIGHT_FOOT: Self = Self(1 << 1);
    pub const LEFT_HAND: Self = Self(1 << 2);
    pub const RIGHT_HAND: Self = Self(1 << 3);
    pub const PELVIS_SEAT: Self = Self(1 << 4);
    /// Ski, snowboard, or skate left rail / edge contact.
    pub const LEFT_EDGE: Self = Self(1 << 5);
    /// Ski, snowboard, or skate right rail / edge contact.
    pub const RIGHT_EDGE: Self = Self(1 << 6);
    pub const AIRBORNE: Self = Self(1 << 7);
    pub const BOTH_FEET: Self = Self(Self::LEFT_FOOT.0 | Self::RIGHT_FOOT.0);
    pub const BOTH_EDGES: Self = Self(Self::LEFT_EDGE.0 | Self::RIGHT_EDGE.0);

    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// Optional world-space contact anchor for IK, foot locking, edge rails, or prop pins.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContactPoint {
    pub active: bool,
    pub world_pos: Vec3,
    pub normal: Vec3,
    pub confidence: f32,
}

impl ContactPoint {
    #[inline]
    #[must_use]
    pub const fn at(world_pos: Vec3, normal: Vec3, confidence: f32) -> Self {
        Self { active: true, world_pos, normal, confidence }
    }
}

/// Per-joint blend weights in `[0.0, 1.0]` for partial-body masked layering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerMask {
    pub weights: [f32; MAX_JOINTS],
    pub root_weight: f32,
}

impl Default for LayerMask {
    fn default() -> Self {
        Self::FULL
    }
}

impl LayerMask {
    pub const FULL: Self = Self { weights: [1.0; MAX_JOINTS], root_weight: 1.0 };
    pub const EMPTY: Self = Self { weights: [0.0; MAX_JOINTS], root_weight: 0.0 };

    #[inline]
    #[must_use]
    pub fn from_indices(indices: &[usize], weight: f32, root_weight: f32) -> Self {
        let mut mask = Self::EMPTY;
        mask.root_weight = root_weight.clamp(0.0, 1.0);
        let w = weight.clamp(0.0, 1.0);
        for &j in indices {
            if j < MAX_JOINTS {
                mask.weights[j] = w;
            }
        }
        mask
    }

    #[inline]
    #[must_use]
    pub fn scaled(mut self, scale: f32) -> Self {
        let s = scale.clamp(0.0, 1.0);
        for w in &mut self.weights {
            *w *= s;
        }
        self.root_weight *= s;
        self
    }
}

/// Multi-channel periodic phase state (primary cycle + 5-channel DeepPhase 2D manifold).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseState {
    /// Primary locomotion cycle phase in `[0, 1)`.
    pub cycle: f32,
    /// Cycle frequency in Hz.
    pub freq_hz: f32,
    /// DeepPhase-ready 5-channel 2D phase manifold: `(a*cos, a*sin)` per channel.
    pub manifold: [[f32; 2]; 5],
}

impl PhaseState {
    #[inline]
    pub fn advance(&mut self, dt: f32) {
        if self.freq_hz > 0.0 && dt > 0.0 {
            self.cycle = (self.cycle + self.freq_hz * dt).rem_euclid(1.0);
        }
    }
}

/// Zero-alloc unified pose carrier shared by every `FlowSource`, layer, and runtime consumer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseFrame {
    pub joint_count: u8,
    /// Ground-projected character world position & heading yaw (rad).
    pub world_pos: Vec3,
    pub world_yaw: f32,
    /// Root (hips) offset in character space & linear velocity (m/s).
    pub hips: Vec3,
    pub hips_vel: Vec3,
    /// Local joint rotations (joint 0 relative to character yaw frame).
    pub rot: [Quat; MAX_JOINTS],
    /// Local joint angular velocities (rad/s rotation vectors).
    pub ang_vel: [Vec3; MAX_JOINTS],
    pub contact: ContactFlags,
    pub foot_anchors: [ContactPoint; 2],
    pub hand_anchors: [ContactPoint; 2],
    pub phase: PhaseState,
}

impl Default for PoseFrame {
    fn default() -> Self {
        Self::new(0)
    }
}

impl PoseFrame {
    #[inline]
    #[must_use]
    pub fn new(joint_count: usize) -> Self {
        Self {
            joint_count: joint_count.min(MAX_JOINTS) as u8,
            world_pos: Vec3::ZERO,
            world_yaw: 0.0,
            hips: Vec3::ZERO,
            hips_vel: Vec3::ZERO,
            rot: [Quat::IDENTITY; MAX_JOINTS],
            ang_vel: [Vec3::ZERO; MAX_JOINTS],
            contact: ContactFlags::NONE,
            foot_anchors: [ContactPoint::default(); 2],
            hand_anchors: [ContactPoint::default(); 2],
            phase: PhaseState::default(),
        }
    }

    #[inline]
    #[must_use]
    pub fn count(&self) -> usize {
        (self.joint_count as usize).min(MAX_JOINTS)
    }

    #[inline]
    pub fn clear_velocities(&mut self) {
        self.hips_vel = Vec3::ZERO;
        self.ang_vel = [Vec3::ZERO; MAX_JOINTS];
    }

    /// Finite-difference angular/linear velocity estimate between `prev` and `self`.
    #[inline]
    pub fn update_velocities_from(&mut self, prev: &Self, dt: f32) {
        if dt <= 1e-6 {
            return;
        }
        let inv_dt = 1.0 / dt;
        self.hips_vel = (self.hips - prev.hips) * inv_dt;
        let n = self.count().min(prev.count());
        for j in 0..n {
            let dq = self.rot[j] * prev.rot[j].inverse();
            let q = if dq.w < 0.0 { -dq } else { dq };
            let (axis, angle) = q.to_axis_angle();
            self.ang_vel[j] = if angle.abs() < 1e-6 { Vec3::ZERO } else { axis * (angle * inv_dt) };
        }
    }
}

/// Convert a quaternion delta to an axis-angle rotation vector.
#[inline]
#[must_use]
pub fn quat_log(q: Quat) -> Vec3 {
    let q = if q.w < 0.0 { -q } else { q };
    let (axis, angle) = q.to_axis_angle();
    if angle.abs() < 1e-6 { Vec3::ZERO } else { axis * angle }
}

/// Convert an axis-angle rotation vector back to a unit quaternion.
#[inline]
#[must_use]
pub fn vec_exp(v: Vec3) -> Quat {
    let a = v.length();
    if a < 1e-6 { Quat::IDENTITY } else { Quat::from_axis_angle(v / a, a) }
}
