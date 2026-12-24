// SPDX-License-Identifier: MPL-2.0
//! Rigid wiper arms and swept wipe paths fitted to the native K10 windshield.

use bevy_math::{Mat4, Quat, Vec3};

const PERIOD_S: f32 = 0.96;
const SWEEP_RAD: f32 = 1.30;
const AXIS: Vec3 = Vec3::new(0.0, 0.554, -0.833);
const PIVOTS: [Vec3; 2] = [
    Vec3::new(-0.492, 1.538, 0.626),
    Vec3::new(0.255, 1.538, 0.626),
];
const BLADE: [Vec3; 2] = [
    Vec3::new(-0.817, 1.679, 0.717),
    Vec3::new(-0.403, 1.704, 0.733),
];

pub(super) fn matrix(index: usize, angle: f32) -> Mat4 {
    let pivot = PIVOTS[index];
    Mat4::from_translation(pivot)
        * Mat4::from_quat(Quat::from_axis_angle(AXIS.normalize(), angle))
        * Mat4::from_translation(-pivot)
}

pub(super) fn blades(angle: f32) -> [[Vec3; 2]; 2] {
    std::array::from_fn(|index| {
        let transform = matrix(index, angle);
        BLADE.map(|point| transform.transform_point3(point + PIVOTS[index] - PIVOTS[0]))
    })
}

pub(super) fn cabin(body: Mat4) -> super::View {
    let eye = body.transform_point3(Vec3::new(-0.412, 1.795, 1.75));
    let forward = body.transform_vector3(Vec3::NEG_Z);
    super::View {
        eye,
        target: eye + forward * 6.0 - Vec3::Y * 0.74,
        fov: 59.0,
    }
}

pub(super) struct Wiper {
    progress: f32,
    pub angle: f32,
    pub sweeps: u32,
}

impl Default for Wiper {
    fn default() -> Self {
        Self {
            progress: 1.0,
            angle: 0.0,
            sweeps: 0,
        }
    }
}

impl Wiper {
    pub fn start(&mut self) {
        if self.progress == 1.0 {
            self.progress = 0.0;
            self.sweeps += 1;
        }
    }

    pub fn advance(&mut self, dt: f32) -> Option<[[Vec3; 2]; 2]> {
        if self.progress == 1.0 {
            return None;
        }
        let old = self.angle;
        self.progress = (self.progress + dt / PERIOD_S).min(1.0);
        self.angle = (std::f32::consts::PI * self.progress).sin().max(0.0) * SWEEP_RAD;
        Some(blades((old + self.angle) * 0.5))
    }
}
