// SPDX-License-Identifier: MPL-2.0
use crate::{Game, stage::look};
use bevy_math::{Mat4, Vec3, proj};
#[path = "models.rs"]
pub(crate) mod models;
pub const SHADER: &str = include_str!("quay.wgsl");
pub fn camera(g: &Game, aspect: f32) -> (Mat4, Vec3) {
    let fov = 2. * ((0.5 * g.camera.fov_deg.to_radians()).tan() / aspect.clamp(1., 1.25)).atan();
    (
        proj::perspective(fov, aspect, 0.034, 233.) * look(g.eye, g.aim),
        g.eye,
    )
}
