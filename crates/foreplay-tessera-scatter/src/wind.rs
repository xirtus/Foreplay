// SPDX-License-Identifier: MPL-2.0
//! Wind through whatever is scattered. The bending itself is `in_wind` in the shader.

/// The wind of one frame, for [`crate::ScatterRenderer::set_wind`]. The default is calm.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Wind {
    /// World x and z, in m/s. 2 stirs leaves, 5 is a breeze, 10 bends everything.
    pub velocity: [f32; 2],
    /// Seconds since any moment you like.
    pub time: f32,
    /// 0 is a steady wind, 1 a gusty one. Gusts travel with the wind.
    pub gusts: f32,
}

/// How a prototype moves in a wind of 5 m/s, for [`crate::ScatterRenderer::set_sway`]. The push
/// grows with the square of the wind's speed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sway {
    /// How sharply its stems curve, in radians per metre of height above the root: about 8 for
    /// grass or clover, 1 for a fern, 0 for a stone. A stem keeps its length as it bends.
    pub bend: f32,
    /// How far its leaves tremble, in metres, each separate part on its own. For foliage on a
    /// branch, which has no root of its own to bend from.
    pub shake: f32,
}

impl Sway {
    /// How far past a bounding radius of `r` the wind can carry it.
    pub(crate) fn slack(&self, r: f32) -> f32 {
        5.2 * self.shake.max(0.0) + if self.bend > 0.0 { r } else { 0.0 }
    }
}
