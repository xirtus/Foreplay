// SPDX-License-Identifier: MPL-2.0
//! What a fall leaves on the ground around the pieces: dust that greys the grass, and crumbs of
//! mortar, brick and wood too small to be parts.

use super::land::unit;
use super::up;
use crate::assembly::Material;
use crate::ground::Ground;
use crate::parts::Part;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};

/// Cells along each side of the map, and the size of one in metres.
pub const SIDE: usize = 192;
const CELL: f32 = 0.25;
/// Crumbs in a cell that is covered, and the most there are in all.
const CRUMBS: f32 = 30.0;
const MOST: f32 = 50_000.0;
/// Materials of the crumbs, as the shader knows them: mortar, brick, wood.
const CRUMB: u32 = 106;
const SHAPES: u32 = 3;

/// How thick the litter lies, 0 to 1, over the land around a building.
#[derive(Debug)]
pub struct Litter {
    ground: Ground,
    corner: Vec2,
    at: Vec<f32>,
    /// Sum over the map when the crumbs were last laid.
    laid: f32,
}

/// Square metres of ground dirtied by a square metre of a material coming down.
fn dirt(m: Material) -> f32 {
    match m {
        Material::Brick | Material::Drywall | Material::CeilingTile => 5.0,
        Material::Concrete | Material::Ceramic | Material::Tile | Material::Slate => 3.0,
        Material::Glass | Material::Steel | Material::Insulation => 0.2,
        _ => 1.0,
    }
}

impl Litter {
    pub fn new(ground: &Ground) -> Self {
        let corner = (ground.lo + ground.hi) * 0.5 - Vec2::splat(SIDE as f32 * CELL * 0.5);
        Self { ground: ground.clone(), corner, at: vec![0.0; SIDE * SIDE], laid: 0.0 }
    }

    /// Head and cells as the shader reads them.
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = bytemuck::cast_slice(&[self.corner.x, self.corner.y, CELL, 0.0]).to_vec();
        out.extend_from_slice(bytemuck::cast_slice(&self.at));
        out
    }

    /// Adds what the fallen parts that lie low have shed. What was dirty stays dirty.
    pub fn fall<'a>(&mut self, fallen: impl Iterator<Item = &'a Part>) {
        const REACH: i32 = 4;
        let mut now = vec![0.0f32; SIDE * SIDE];
        for p in fallen {
            let c = p.center;
            if c.z - p.reach().z > self.ground.height(c.x, c.y) + 0.7 {
                continue;
            }
            let mut h = p.half.to_array();
            h.sort_by(f32::total_cmp);
            let much = 4.0 * h[1] * h[2] * dirt(p.material);
            let m = (c.truncate() - self.corner) / CELL;
            let (i, j) = (m.x.floor() as i32, m.y.floor() as i32);
            // a bell half a metre wide holding `much`
            let bell = |c: i32, m: f32| (-((c as f32 + 0.5 - m) * CELL).powi(2) * 6.0).exp();
            let across: [f32; 2 * REACH as usize + 1] = std::array::from_fn(|k| much * 1.9 * bell(i - REACH + k as i32, m.x));
            for y in (j - REACH).max(0)..=(j + REACH).min(SIDE as i32 - 1) {
                let b = bell(y, m.y);
                for x in (i - REACH).max(0)..=(i + REACH).min(SIDE as i32 - 1) {
                    now[y as usize * SIDE + x as usize] += b * across[(x - i + REACH) as usize];
                }
            }
        }
        for (a, n) in self.at.iter_mut().zip(now) {
            *a = a.max(1.0 - (-n).exp());
        }
    }

    /// The crumbs, when there is clearly more litter than when they were last laid.
    pub fn crumbs(&mut self, seed: u32) -> Option<Vec<ScatterInstance>> {
        let sum: f32 = self.at.iter().sum();
        if sum < self.laid * 1.10 + 2.0 {
            return None;
        }
        self.laid = sum;
        let each = CRUMBS.min(MOST / self.at.iter().map(|v| v.powf(1.4)).sum::<f32>());
        let mut out = Vec::new();
        for (cell, &v) in self.at.iter().enumerate() {
            // each cell always lays its crumbs in the same order and places
            let many = v.powf(1.4) * each;
            // what is left over from whole crumbs falls to some cells and not to others
            for k in 0..(many + unit(cell as u32 ^ 0x5bd1)) as u32 {
                let r = |n: u32| unit((cell as u32).wrapping_mul(1009) + k * 11 + n);
                let p = self.corner + Vec2::new((cell % SIDE) as f32 + r(0), (cell / SIDE) as f32 + r(1)) * CELL;
                let size = 0.003 + 0.022 * r(2).powi(5) + 0.004 * r(3);
                let stuff = [0, 0, 0, 1, 1, 1, 2][(r(4) * 6.99) as usize];
                let turn = Quat::from_euler(bevy_math::EulerRot::XYZ, r(5) * 6.3, r(6) * 6.3, r(7) * 6.3);
                let long = if stuff == 2 { Vec3::new(3.0, 0.5, 0.35) } else { Vec3::new(1.0, 0.65 + 0.35 * r(8), 0.6) };
                let turn = if stuff == 2 { Quat::from_rotation_y(r(5) * 6.3) } else { turn };
                let c = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| turn * a * (a.dot(long) * size));
                let t = up(p.extend(self.ground.height(p.x, p.y) + size * 0.45));
                let row = |i: usize| [c[0][i], c[1][i], c[2][i], t[i]];
                out.push(ScatterInstance { m: [row(0), row(1), row(2)], proto: stuff * SHAPES + (r(9) * 2.99) as u32, seed, a: 0.0, sat: 0.0 });
            }
        }
        Some(out)
    }
}

/// A cube with its corners moved about.
fn crumb(seed: u32) -> ScatterLod {
    let corner = |i: u32| {
        let r = |k: u32| 0.45 + 0.55 * unit(seed * 97 + i * 5 + k);
        let side = |b: u32| if i >> b & 1 == 1 { 1.0 } else { -1.0 };
        Vec3::new(side(0) * r(0), side(1) * r(1), side(2) * r(2))
    };
    let mut m = ScatterLod::default();
    for [a, b, c, d] in [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]] {
        for t in [[a, b, c], [a, c, d]] {
            let p = t.map(corner);
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or(Vec3::Y);
            for v in p {
                m.indices.push(m.vertices.len() as u32);
                m.vertices.push(ScatterVertex { pos: v.into(), normal: n.into(), uv: [0.5; 2], aux: 1.0 });
            }
        }
    }
    m.min_px = 0.9;
    m
}

pub fn prototypes() -> Vec<ScatterPrototype> {
    (0..3 * SHAPES).map(|k| ScatterPrototype { lods: vec![crumb(k + 1)], material: CRUMB + k / SHAPES, two_sided: false }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bricks_leave_crumbs_where_they_lie_and_nowhere_else() {
        let ground = Ground { lo: Vec2::ZERO, hi: Vec2::splat(8.0), seed: 1, shape: Some(|_, _| 0.0) };
        let mut l = Litter::new(&ground);
        assert!(l.crumbs(0).is_none(), "clean before the fall");
        let brick = |x: f32, z: f32| Part { material: Material::Brick, center: Vec3::new(x, 4.0, z), half: Vec3::new(0.11, 0.05, 0.03), ..Default::default() };
        let heap: Vec<Part> = (0..60).map(|i| brick(2.0 + 0.02 * i as f32, 0.05)).chain([brick(6.0, 5.0)]).collect();
        l.fall(heap.iter());
        let crumbs = l.crumbs(0).expect("litter");
        assert!(crumbs.len() > 100);
        assert!(crumbs.iter().all(|c| c.m[0][3] < 4.6), "one still in the air has shed nothing yet");
        l.fall(heap.iter());
        assert!(l.crumbs(0).is_none(), "the same heap adds nothing");
    }
}
