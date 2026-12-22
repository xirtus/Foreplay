// SPDX-License-Identifier: MPL-2.0
use crate::{Game, stage::look};
use bevy_math::{Mat4, Vec3, proj, vec3};
#[path = "models.rs"]
pub(crate) mod models;
use models::ground;
pub const SHADER: &str = include_str!("dawn.wgsl");
pub fn clip(g: &Game, aspect: f32) -> Mat4 {
    camera(g, aspect).0
}
pub fn camera(g: &Game, aspect: f32) -> (Mat4, Vec3) {
    let p = ground(g.pos);
    let eye = p + vec3(0., 5.6, 7.55);
    let aim = p + vec3(0., 1.18, -0.65);
    (
        proj::perspective(0.88 / aspect.clamp(0.72, 1.), aspect, 0.08, 160.) * look(eye, aim),
        eye,
    )
}
