// SPDX-License-Identifier: MPL-2.0
//! How scattered things answer what happens to the ground under them. Which of them are gone is
//! decided here on the CPU exactly as in the shader's `respond`; tests hold the two together.

use foreplay_ground::{Cell, GroundMap};

use crate::{ScatterInstance, ScatterLod};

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
    /// Soft things lying on it (leaves): like `Rigid`, but they are pressed flat where the ground
    /// is worn.
    Litter = 3,
    /// What grows from it (moss, grass, ferns). Every blade, stem and leaflet answers on its own:
    /// it lies flat where a foot was, is torn off over a hole, and thins out as the living cover
    /// goes. It never stretches. A part is a piece of the mesh that touches the rest at no
    /// vertex.
    Living = 4,
    /// The pile of a rug or a felt's nap, of any height, on a floor. Where the ground is worn every
    /// fibre leans over its own foot at its full length, away from the instance's +y and along
    /// its +x, the way the nap runs. It follows every rise and fall, and thins out as the living
    /// cover goes.
    Pile = 5,
}

/// The instance as the ground lets it stand, or `None` where it is gone. Lying down is left
/// to the shader, part by part.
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
    if how == GroundResponse::Pile {
        return (chance(inst.seed) < 1.0 + g.growth).then_some(o);
    }
    let mut left = (1.5 + g.height * 25.0).clamp(0.0, 1.0);
    if how == GroundResponse::Living {
        left = left.min(1.0 + g.growth);
    }
    (chance(inst.seed) < left).then_some(o)
}

/// How far past its own bounding radius `r` the ground can carry a thing.
pub(crate) fn slack(how: GroundResponse, moved: f32, r: f32) -> f32 {
    match how {
        GroundResponse::Ignore | GroundResponse::Rigid => 0.0,
        GroundResponse::Litter | GroundResponse::Living | GroundResponse::Pile if moved > 0.0 => moved + r,
        _ => moved,
    }
}

/// The largest rise or fall in these cells; a hair more than nothing if they are only worn.
pub(crate) fn moved(cells: &[Cell]) -> f32 {
    cells.iter().fold(0.0, |m, c| m.max(c.height.abs()).max(if c.wear > 0.0 { 1e-4 } else { 0.0 }))
}

/// For every vertex the foot of its part (the middle of the part, at its lowest point) and a
/// number of the part's own, packed into the prototype's bounding sphere as four `snorm16`.
pub(crate) fn parts(lod: &ScatterLod, center: [f32; 3], radius: f32) -> Vec<[i16; 4]> {
    let mut leader: Vec<u32> = (0..lod.vertices.len() as u32).collect();
    fn find(leader: &mut [u32], mut i: u32) -> u32 {
        while leader[i as usize] != i {
            leader[i as usize] = leader[leader[i as usize] as usize];
            i = leader[i as usize];
        }
        i
    }
    // vertices at the same place hold together, and so do the corners of a triangle
    let mut first = std::collections::HashMap::new();
    let same = (0..).zip(&lod.vertices).map(|(i, v)| [i, *first.entry(v.pos.map(|c| (c + 0.0).to_bits())).or_insert(i)]);
    let same: Vec<[u32; 2]> = same.collect();
    for [a, b] in same.into_iter().chain(lod.indices.chunks_exact(3).flat_map(|t| [[t[0], t[1]], [t[0], t[2]]])) {
        let (a, b) = (find(&mut leader, a), find(&mut leader, b));
        leader[a.max(b) as usize] = a.min(b);
    }
    // sum of x, sum of z, lowest y, count
    let mut sums = vec![[0.0f32, 0.0, f32::MAX, 0.0]; lod.vertices.len()];
    for (i, v) in lod.vertices.iter().enumerate() {
        let s = &mut sums[find(&mut leader, i as u32) as usize];
        *s = [s[0] + v.pos[0], s[1] + v.pos[2], s[2].min(v.pos[1]), s[3] + 1.0];
    }
    let pack = |v: f32| (v.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
    let r = radius.max(1e-9);
    (0..lod.vertices.len() as u32)
        .map(|i| {
            let part = find(&mut leader, i);
            let [x, z, low, n] = sums[part as usize];
            [pack((x / n - center[0]) / r), pack((low - center[1]) / r), pack((z / n - center[2]) / r), pack(chance(part))]
        })
        .collect()
}

/// Evenly spread 0..1, the shader's `scatter_chance`.
fn chance(seed: u32) -> f32 {
    let h = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    (((h >> 22) ^ h) >> 8) as f32 / 16_777_216.0
}
