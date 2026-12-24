// SPDX-License-Identifier: MPL-2.0
//! How plants move with the water, on the CPU: the same sums as `shaders/sway.wgsl`. For tests,
//! and for whoever needs to know where a plant is (a fish that hides in it, a diver who grabs it).
use crate::SeaVertex;
use bevy_math::{Quat, Vec3, Vec4, Vec4Swizzles};
use bytemuck::{Pod, Zeroable};

/// The water at one plant, in the plant's own space (see [`Water::turned`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Water {
    /// Metres a second: surge, current and whoever swims by, added up.
    pub velocity: [f32; 3],
    /// How far the surface of the sea is raised here, in metres.
    pub lift: f32,
    /// Metres a second squared; makes loose ends lag behind the root. Zero is allowed.
    pub acceleration: [f32; 3],
    /// Seconds.
    pub time: f32,
}

impl Water {
    /// World water as a plant that is turned by `yaw` radians round `y` feels it.
    #[must_use]
    pub fn turned(self, yaw: f32) -> Self {
        let back = Quat::from_rotation_y(-yaw);
        Self {
            velocity: (back * Vec3::from(self.velocity)).to_array(),
            acceleration: (back * Vec3::from(self.acceleration)).to_array(),
            ..self
        }
    }
}

/// Where `v` is in this water, and its normal.
#[must_use]
pub fn moved(v: &SeaVertex, water: &Water) -> [Vec3; 2] {
    let (position, normal) = (Vec3::from(v.position), Vec3::from(v.normal));
    let [far, limp, phase, flutter] = v.sway;
    let hold = Vec4::from(v.hold);
    let afloat = v.look[3];
    let late = ((far + hold.w) * 0.35).min(0.9);
    let stream = (Vec3::from(water.velocity) - Vec3::from(water.acceleration) * late)
        * Vec3::new(1.0, 0.0, 1.0);
    let speed = stream.length();
    let to = if speed > 1e-5 {
        stream / speed
    } else {
        Vec3::X
    };
    let yielded = speed * speed / (speed * speed + 0.09);

    let stem = hold.xyz();
    let lean = limp * yielded;
    let bow = lean.max(1e-4);
    let up = stem.y.max(0.0);
    let over = up * (1.0 - bow.cos()) / bow;
    let sink = up * (1.0 - bow.sin() / bow) * (1.0 - afloat);
    let bent = stem + to * over + Vec3::Y * (water.lift * afloat - sink);
    let tip = Quat::from_axis_angle(Vec3::new(to.z, 0.0, -to.x), lean * (1.0 - afloat));

    let points = Vec3::new(phase.cos(), 0.0, phase.sin());
    let ease = (hold.w / 0.22).clamp(0.0, 1.0);
    let swing = 1.25 * yielded * ease * ease * (3.0 - 2.0 * ease) * points.cross(to).y;
    let turn = Quat::from_rotation_y(swing) * tip;
    let (away, n) = (turn * (position - stem), turn * normal);

    let beat = (far + hold.w) * 12.0 - water.time * 2.3 + phase * 5.0;
    let reach = flutter * (0.25 + 0.75 * yielded);
    let run = if hold.w > 1e-5 {
        (away + Vec3::Y * 1e-5).normalize()
    } else {
        Vec3::Y
    };
    let beside = (run.cross(Vec3::new((phase * 3.0).sin(), 0.31, (phase * 3.0).cos()))
        + Vec3::X * 1e-5)
        .normalize();
    let n = (n - run * (n.dot(beside) * reach * 12.0 * beat.cos())).normalize();
    [bent + away + beside * (reach * beat.sin()), n]
}
