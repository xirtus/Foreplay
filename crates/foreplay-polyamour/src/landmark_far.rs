// SPDX-License-Identifier: MPL-2.0
//! The far-away form of a landmark (`foreplay-polyamour::landmark_far`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A building made of its real pieces carries thousands that no one outside can see: fill,
//! floors and piers behind the walls, backing stones, the iron inside a statue. [`far_of`] keeps
//! only the pieces that a ray from outside can reach, with the same storeys and each kept piece
//! on the same storey, so the wrecker can swap in the full pieces storey by storey before
//! anything breaks. A recipe with a far form of its own lists it in
//! [`crate::landmark_set::FAR`]; [`crate::landmark_set::Landmark::build_far`] picks one or the other.

use crate::building_model::{BuildingModel, ModelBox, Stuff};
use bevy_math::{DVec3, IVec3};
use rayon::prelude::*;
use std::collections::HashMap;

/// Spacing of the rays, metres.
pub const RAY_STEP: f64 = 0.5;
/// Most rays across one side of the view, so very large models stay quick.
const MOST_RAYS: f64 = 600.0;
/// A piece stops a ray when its mesh fills at least this share of its box; a ring, a railing or
/// a thin curved plate lets the rays past its box and is kept if it is hit.
const SOLID: f64 = 0.45;
const CELL: f64 = 2.0;

fn see_through(s: Stuff) -> bool {
    matches!(s, Stuff::Glass | Stuff::StainedGlass | Stuff::Water)
}

/// Where a ray meets a box, as the distance along it, if it does.
fn hit(b: &ModelBox, o: DVec3, d: DVec3) -> Option<f64> {
    let p = o - b.center;
    let (mut lo, mut hi) = (f64::MIN, f64::MAX);
    for k in 0..3 {
        let a = b.axes[k];
        let (e, f) = (a.dot(p), a.dot(d));
        let h = b.half[k] + 1e-4;
        if f.abs() < 1e-12 {
            if e.abs() > h {
                return None;
            }
            continue;
        }
        let (t0, t1) = ((-h - e) / f, (h - e) / f);
        lo = lo.max(t0.min(t1));
        hi = hi.min(t0.max(t1));
        if lo > hi {
            return None;
        }
    }
    (hi >= 0.0).then_some(lo.max(0.0))
}

fn reach(b: &ModelBox) -> DVec3 {
    b.axes[0].abs() * b.half.x + b.axes[1].abs() * b.half.y + b.axes[2].abs() * b.half.z
}

/// Which pieces of `m` can be seen from outside.
#[must_use]
pub fn seen(m: &BuildingModel) -> Vec<bool> {
    let boxes = m.boxes();
    let Some((lo, hi)) = m.bounds() else {
        return Vec::new();
    };
    let vol = crate::demolish::volumes(m);
    let opaque: Vec<bool> = m
        .pieces
        .iter()
        .zip(&boxes)
        .map(|(p, b)| {
            let s = &m.shapes[p.shape as usize];
            let e = s.hi - s.lo;
            let full = (e.x * e.y * e.z).max(1e-9);
            !see_through(b.stuff) && vol[p.shape as usize] / full >= SOLID
        })
        .collect();
    let mut grid: HashMap<IVec3, Vec<u32>> = HashMap::new();
    let cell = |p: DVec3| ((p - lo) / CELL).floor().as_ivec3();
    for (i, b) in boxes.iter().enumerate() {
        let r = reach(b);
        let (a, z) = (cell(b.center - r), cell(b.center + r));
        for x in a.x..=z.x {
            for y in a.y..=z.y {
                for w in a.z..=z.z {
                    grid.entry(IVec3::new(x, y, w)).or_default().push(i as u32);
                }
            }
        }
    }
    let size = ((hi - lo) / CELL).ceil().as_ivec3();
    let mid = (lo + hi) * 0.5;
    let radius = (hi - lo).length() * 0.5 + 1.0;
    let mut dirs = Vec::new();
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                if (x, y, z) != (0, 0, 0) {
                    dirs.push(DVec3::new(f64::from(x), f64::from(y), f64::from(z)).normalize());
                }
            }
        }
    }
    let found: Vec<Vec<u32>> = dirs
        .par_iter()
        .map(|&d| {
            let u = d.any_orthonormal_vector();
            let v = d.cross(u);
            let step = RAY_STEP.max(2.0 * radius / MOST_RAYS);
            let n = (2.0 * radius / step).ceil() as i32;
            let mut out = Vec::new();
            for i in 0..n {
                for j in 0..n {
                    let o = mid - d * radius
                        + u * (-radius + step * (f64::from(i) + 0.5))
                        + v * (-radius + step * (f64::from(j) + 0.5));
                    march(&boxes, &opaque, &grid, lo, size, o, d, &mut out);
                }
            }
            out
        })
        .collect();
    let mut seen = vec![false; boxes.len()];
    for i in found.into_iter().flatten() {
        seen[i as usize] = true;
    }
    seen
}

/// Walks one ray through the grid, marking what it meets up to and including the first piece
/// that stops it.
#[allow(clippy::too_many_arguments)]
fn march(
    boxes: &[ModelBox],
    opaque: &[bool],
    grid: &HashMap<IVec3, Vec<u32>>,
    lo: DVec3,
    size: IVec3,
    o: DVec3,
    d: DVec3,
    out: &mut Vec<u32>,
) {
    // into the grid's box
    let g_hi = lo + size.as_dvec3() * CELL;
    let (mut t0, mut t1) = (0.0_f64, f64::MAX);
    for k in 0..3 {
        if d[k].abs() < 1e-12 {
            if o[k] < lo[k] || o[k] > g_hi[k] {
                return;
            }
            continue;
        }
        let (a, b) = ((lo[k] - o[k]) / d[k], (g_hi[k] - o[k]) / d[k]);
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
    }
    if t0 > t1 {
        return;
    }
    let start = o + d * (t0 + 1e-6);
    let mut c = ((start - lo) / CELL)
        .floor()
        .as_ivec3()
        .clamp(IVec3::ZERO, size - IVec3::ONE);
    let stepi = IVec3::new(
        d.x.signum() as i32,
        d.y.signum() as i32,
        d.z.signum() as i32,
    );
    let next = |k: usize, c: IVec3| {
        if d[k].abs() < 1e-12 {
            return f64::MAX;
        }
        let edge = lo[k] + CELL * f64::from(c[k] + i32::from(d[k] > 0.0));
        (edge - o[k]) / d[k]
    };
    let mut hits: Vec<(f64, u32)> = Vec::new();
    loop {
        let exit = next(0, c).min(next(1, c)).min(next(2, c));
        if let Some(list) = grid.get(&c) {
            hits.clear();
            hits.extend(list.iter().filter_map(|&i| {
                hit(&boxes[i as usize], o, d)
                    .filter(|&t| t <= exit + 1e-6)
                    .map(|t| (t, i))
            }));
            hits.sort_by(|a, b| a.0.total_cmp(&b.0));
            for &(_, i) in &hits {
                out.push(i);
                if opaque[i as usize] {
                    return;
                }
            }
        }
        let k = if next(0, c) <= next(1, c) && next(0, c) <= next(2, c) {
            0
        } else if next(1, c) <= next(2, c) {
            1
        } else {
            2
        };
        c[k] += stepi[k];
        if c[k] < 0 || c[k] >= size[k] {
            return;
        }
    }
}

/// The far form: only what can be seen, same storeys, shapes that are left unused dropped.
#[must_use]
pub fn far_of(m: &BuildingModel) -> BuildingModel {
    let keep = seen(m);
    let mut out = BuildingModel {
        storeys: m.storeys.clone(),
        tint: m.tint,
        bears: m.bears,
        storey: m.storey,
        ..Default::default()
    };
    let mut shape_of: HashMap<u32, u32> = HashMap::new();
    let mut piece_of: HashMap<u32, u32> = HashMap::new();
    for (i, p) in m.pieces.iter().enumerate().filter(|(i, _)| keep[*i]) {
        let s = *shape_of.entry(p.shape).or_insert_with(|| {
            out.shapes.push(m.shapes[p.shape as usize].clone());
            (out.shapes.len() - 1) as u32
        });
        piece_of.insert(i as u32, out.pieces.len() as u32);
        out.pieces.push(crate::building_model::ModelPiece {
            shape: s,
            ..p.clone()
        });
    }
    for c in &m.contacts {
        if let (Some(&a), Some(&b)) = (piece_of.get(&c.a), piece_of.get(&c.b)) {
            out.contacts
                .push(crate::building_model::Contact { a, b, ..c.clone() });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box of four walls round a block inside: the block is hidden, the walls are not.
    #[test]
    fn hidden_block_is_dropped() {
        let mut m = BuildingModel {
            bears: true,
            ..Default::default()
        };
        m.block(
            DVec3::new(-5.0, 0.0, -5.0),
            DVec3::new(5.0, 0.5, 5.0),
            0.0,
            Stuff::Concrete,
        );
        m.block(
            DVec3::new(-5.0, 6.0, -5.0),
            DVec3::new(5.0, 6.5, 5.0),
            0.0,
            Stuff::Concrete,
        );
        m.block(
            DVec3::new(-5.0, 0.5, -5.0),
            DVec3::new(-4.5, 6.0, 5.0),
            0.0,
            Stuff::Brick,
        );
        m.block(
            DVec3::new(4.5, 0.5, -5.0),
            DVec3::new(5.0, 6.0, 5.0),
            0.0,
            Stuff::Brick,
        );
        m.block(
            DVec3::new(-4.5, 0.5, -5.0),
            DVec3::new(4.5, 6.0, -4.5),
            0.0,
            Stuff::Brick,
        );
        m.block(
            DVec3::new(-4.5, 0.5, 4.5),
            DVec3::new(4.5, 6.0, 5.0),
            0.0,
            Stuff::Brick,
        );
        m.block(
            DVec3::new(-1.0, 0.5, -1.0),
            DVec3::new(1.0, 2.0, 1.0),
            0.0,
            Stuff::Timber,
        );
        let far = far_of(&m);
        assert_eq!(far.pieces.len(), 6);
        assert!(far.shapes.iter().all(|s| s.stuff != Stuff::Timber));
    }

    /// Behind a window the block can be seen.
    #[test]
    fn seen_through_glass() {
        let mut m = BuildingModel {
            bears: true,
            ..Default::default()
        };
        m.block(
            DVec3::new(-5.0, 0.0, -5.0),
            DVec3::new(5.0, 0.5, 5.0),
            0.0,
            Stuff::Concrete,
        );
        m.block(
            DVec3::new(-5.0, 6.0, -5.0),
            DVec3::new(5.0, 6.5, 5.0),
            0.0,
            Stuff::Concrete,
        );
        m.block(
            DVec3::new(-5.0, 0.5, -5.0),
            DVec3::new(-4.5, 6.0, 5.0),
            0.0,
            Stuff::Glass,
        );
        m.block(
            DVec3::new(4.5, 0.5, -5.0),
            DVec3::new(5.0, 6.0, 5.0),
            0.0,
            Stuff::Brick,
        );
        m.block(
            DVec3::new(-4.5, 0.5, -5.0),
            DVec3::new(4.5, 6.0, -4.5),
            0.0,
            Stuff::Brick,
        );
        m.block(
            DVec3::new(-4.5, 0.5, 4.5),
            DVec3::new(4.5, 6.0, 5.0),
            0.0,
            Stuff::Brick,
        );
        m.block(
            DVec3::new(-1.0, 0.5, -1.0),
            DVec3::new(1.0, 2.0, 1.0),
            0.0,
            Stuff::Timber,
        );
        assert_eq!(far_of(&m).pieces.len(), 7);
    }
}
