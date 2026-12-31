// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-alloc momentum-conserving spring inertializer and universal `FlowSource` trait.

use crate::control::halflife_to_damping;
use crate::flow_engine::bus::{EventSink, FlowBus};
use crate::flow_engine::pose::{LayerMask, MAX_JOINTS, PoseFrame, quat_log, vec_exp};
use bevy_math::Vec3;

/// Priority tier for layered composition inside `FlowEngine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LayerTier {
    Base = 0,
    Overlay = 1,
    Additive = 2,
    Reflex = 3,
}

/// Parameters governing a momentum-conserving spring-inertialized transition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowTransition {
    pub halflife_root: f32,
    pub halflife_limbs: f32,
    pub preserve_phase: bool,
    pub preserve_momentum: bool,
}

impl Default for FlowTransition {
    fn default() -> Self {
        Self {
            halflife_root: 0.14,
            halflife_limbs: 0.09,
            preserve_phase: true,
            preserve_momentum: true,
        }
    }
}

#[inline]
fn decay_spring(x: Vec3, v: Vec3, halflife: f32, dt: f32) -> (Vec3, Vec3) {
    let y = halflife_to_damping(halflife.max(1e-4)) * 0.5;
    let j1 = v + x * y;
    let e = (-y * dt).exp();
    (e * (x + j1 * dt), e * (v - j1 * y * dt))
}

/// Zero-alloc critically damped spring inertializer operating directly on [`PoseFrame`].
#[derive(Clone, Copy, Debug)]
pub struct SpringInertializer {
    pub config: FlowTransition,
    pub rot_off: [Vec3; MAX_JOINTS],
    pub rot_vel: [Vec3; MAX_JOINTS],
    pub hips_off: Vec3,
    pub hips_vel: Vec3,
    pub active_joints: u8,
}

impl Default for SpringInertializer {
    fn default() -> Self {
        Self::new(FlowTransition::default())
    }
}

impl SpringInertializer {
    #[inline]
    #[must_use]
    pub const fn new(config: FlowTransition) -> Self {
        Self {
            config,
            rot_off: [Vec3::ZERO; MAX_JOINTS],
            rot_vel: [Vec3::ZERO; MAX_JOINTS],
            hips_off: Vec3::ZERO,
            hips_vel: Vec3::ZERO,
            active_joints: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.rot_off = [Vec3::ZERO; MAX_JOINTS];
        self.rot_vel = [Vec3::ZERO; MAX_JOINTS];
        self.hips_off = Vec3::ZERO;
        self.hips_vel = Vec3::ZERO;
        self.active_joints = 0;
    }

    /// Capture transition offset from `src` (displayed) to `dst` (new source).
    pub fn transition(&mut self, src: &PoseFrame, dst: &PoseFrame) {
        let n = src.count().max(dst.count()).min(MAX_JOINTS);
        self.active_joints = n as u8;
        for j in 0..n {
            self.rot_off[j] = quat_log(src.rot[j] * dst.rot[j].inverse());
            self.rot_vel[j] = if self.config.preserve_momentum {
                src.ang_vel[j] - dst.ang_vel[j]
            } else {
                Vec3::ZERO
            };
        }
        self.hips_off = src.hips - dst.hips;
        self.hips_vel = if self.config.preserve_momentum {
            src.hips_vel - dst.hips_vel
        } else {
            Vec3::ZERO
        };
    }

    /// Advance spring decay by `dt` and apply offsets to `pose` in place (zero alloc).
    /// Clears `active_joints` (via [`Self::reset`]) once all offsets and velocities converge.
    pub fn apply(&mut self, pose: &mut PoseFrame, dt: f32) {
        const POS_EPS_SQ: f32 = 1e-10; // (1e-5 rad or m)^2
        const VEL_EPS_SQ: f32 = 1e-8; // (1e-4 rad/s or m/s)^2
        let active = self.active_joints as usize;
        let n = active.min(pose.count());
        let h_root = self.config.halflife_root;
        let h_limb = self.config.halflife_limbs;
        let mut settled = true;
        for j in 0..n {
            let hl = if j <= 3 { h_root } else { h_limb };
            let (ox, ov) = decay_spring(self.rot_off[j], self.rot_vel[j], hl, dt);
            self.rot_off[j] = ox;
            self.rot_vel[j] = ov;
            if ox.length_squared() > POS_EPS_SQ || ov.length_squared() > VEL_EPS_SQ {
                settled = false;
            }
            pose.rot[j] = (vec_exp(ox) * pose.rot[j]).normalize();
            pose.ang_vel[j] += ov;
        }
        for j in n..active {
            if self.rot_off[j].length_squared() > POS_EPS_SQ
                || self.rot_vel[j].length_squared() > VEL_EPS_SQ
            {
                settled = false;
                break;
            }
        }
        let (hx, hv) = decay_spring(self.hips_off, self.hips_vel, h_root, dt);
        self.hips_off = hx;
        self.hips_vel = hv;
        if hx.length_squared() > POS_EPS_SQ || hv.length_squared() > VEL_EPS_SQ {
            settled = false;
        }
        pose.hips += hx;
        pose.hips_vel += hv;
        if settled {
            self.reset();
        }
    }

    /// Maximum remaining joint offset magnitude in radians (for convergence checks).
    #[inline]
    #[must_use]
    pub fn max_offset_rad(&self) -> f32 {
        let mut m = 0.0f32;
        for j in 0..self.active_joints as usize {
            m = m.max(self.rot_off[j].length());
        }
        m
    }
}

/// Universal trait implemented by every modular motion generator inside Instinct FLOW.
pub trait FlowSource {
    fn tier(&self) -> LayerTier;
    fn mask(&self) -> LayerMask {
        LayerMask::FULL
    }
    fn evaluate(&mut self, bus: &FlowBus, dt: f32, out: &mut PoseFrame, events: &mut EventSink);
}
