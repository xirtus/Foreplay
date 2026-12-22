// SPDX-License-Identifier: MPL-2.0
//! How scattered things answer what happens to the ground under them. Which of them are gone is
//! decided here on the CPU exactly as in the shader's `respond`; tests hold the two together.

use foreplay_ground::GroundMap;

use crate::ScatterInstance;

/// How a prototype answers the ground map given to
/// [`crate::ScatterRenderer::set_ground`]. The map says how the ground changed, so on an
/// untouched map every response looks the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum GroundResponse {
    /// Stays as placed: rocks, trees, everything overhead.
    #[default]
    Ignore = 0,
    /// Is the ground: every vertex rises and falls with it.
    Surface = 1,
    /// Hard things lying on it (pebbles, twigs): sink whole, are buried by a heap, and go where a
    /// hole is dug.
    Rigid = 2,
    /// Soft things lying on it (leaves): like `Rigid`, but they drape into every dent and are
    /// pressed flat where the ground is worn.
    Litter = 3,
    /// What grows from it (moss, grass, ferns): like `Litter`, and it thins out as the living
    /// cover goes.
    Living = 4,
}

/// The instance as the ground lets it stand, or `None` where it is gone. Bending is left to the
/// shader, vertex by vertex.
#[must_use]
pub fn respond(inst: &ScatterInstance, how: GroundResponse, map: &GroundMap) -> Option<ScatterInstance> {
    if matches!(how, GroundResponse::Ignore | GroundResponse::Surface) {
        return Some(*inst);
    }
    let g = map.at(inst.m[0][3], inst.m[2][3]);
    let mut o = *inst;
    if how == GroundResponse::Rigid {
        o.m[1][3] += g.height.min(0.0);
    }
    let mut left = (1.5 + g.height * 25.0).clamp(0.0, 1.0);
    if how == GroundResponse::Living {
        left = left.min(1.0 + g.growth);
    }
    (chance(inst.seed) < left).then_some(o)
}

/// How far past its own bounds the ground can carry a thing.
pub(crate) fn slack(how: GroundResponse, map: &GroundMap) -> f32 {
    match how {
        GroundResponse::Ignore | GroundResponse::Rigid => 0.0,
        _ => map.cells().iter().fold(0.0, |m, c| m.max(c.height.abs())),
    }
}

/// Evenly spread 0..1, the shader's `scatter_chance`.
fn chance(seed: u32) -> f32 {
    let h = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    (((h >> 22) ^ h) >> 8) as f32 / 16_777_216.0
}
