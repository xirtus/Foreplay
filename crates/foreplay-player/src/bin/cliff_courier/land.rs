// SPDX-License-Identifier: MPL-2.0
use crate::{Game, stage::look};
use bevy_math::{Mat4, Vec3, proj, vec3};
#[path = "models.rs"]
pub(crate) mod models;
// A shared set of stone, sea, timber, gold and enamel materials.
pub const SHADER: &str = include_str!("../harbor_relay/quay.wgsl");
pub fn camera(g: &Game, aspect: f32) -> (Mat4, Vec3) {
    let t = (g.feet.z + 3.62).abs();
    let low = (1. - (t - 0.2).max(0.) / 2.8).clamp(0., 1.);
    let angle = (43. + g.view[0]).to_radians();
    let pitch = (g.view[1] + 8.).to_radians();
    let aim = g.feet
        + vec3(
            0.,
            1.22 - 0.47 * low,
            if g.next < 5 {
                -0.87 * (1. - low)
            } else {
                -0.23
            },
        );
    let normal = vec3(
        angle.sin() * pitch.cos(),
        pitch.sin(),
        angle.cos() * pitch.cos(),
    );
    let back = normal.lerp(vec3(1., 0.047, 0.08), low);
    let eye = aim
        + back
            * (if g.climb.is_some() {
                5.76
            } else if g.next >= 7 {
                4.73
            } else {
                6.16 - 1.4 * low
            });
    (
        proj::perspective(0.91 / aspect.clamp(0.73, 1.), aspect, 0.058, 220.) * look(eye, aim),
        eye,
    )
}
