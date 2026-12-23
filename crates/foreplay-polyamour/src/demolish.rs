// SPDX-License-Identifier: MPL-2.0
//! Can this model be demolished? (`foreplay-polyamour::demolish`)
//!
//! Licensed under `MPL-2.0`.
//!
//! `foreplay-hometown` breaks any [`BuildingModel`] that is made of real pieces. [`Structure::of`]
//! finds what holds what, for the wrecker and for the check alike, and [`demolishable`] is the test
//! every recipe should have. The rules are in `docs/design/demolish-anything.md`.

use crate::building_model::{BuildingModel, ModelBox, Stuff};
use bevy_math::{DVec3, IVec3};
use std::collections::HashMap;

/// Bearing pieces closer than this touch, metres.
pub const TOUCH: f64 = 0.004;
/// Farthest a hung piece may be from what holds it.
pub const HANG: f64 = 0.30;
/// Bearing pieces stand on the ground when their foot is less than this above it. The ground is at
/// height 0, or at the lowest bearing piece if that is higher.
pub const FOOT: f64 = 0.05;
/// Most pieces of a model that is to break in full detail.
pub const MOST_BEARING: usize = 20_000;
pub const MOST: usize = 60_000;

/// What holds a piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Held {
    /// Bears, and is joined to the ground through others.
    Bears,
    /// Bears and stands on the ground itself.
    Stands,
    /// Hangs on another piece.
    On(u32),
    /// Nothing holds it.
    Not,
}

/// What holds what in a model.
#[derive(Clone, Debug, Default)]
pub struct Structure {
    pub boxes: Vec<ModelBox>,
    pub held: Vec<Held>,
    /// Height of the ground under the model.
    pub ground: f64,
}

/// Metres between two boxes along the direction that parts them most; negative when they overlap.
/// Never more than the real distance.
#[must_use]
pub fn gap(a: &ModelBox, b: &ModelBox) -> f64 {
    let d = b.center - a.center;
    let r = |m: &ModelBox, n: DVec3| {
        (0..3)
            .map(|k| m.half[k] * m.axes[k].dot(n).abs())
            .sum::<f64>()
    };
    a.axes
        .iter()
        .chain(&b.axes)
        .map(|&n| d.dot(n).abs() - r(a, n) - r(b, n))
        .fold(f64::MIN, f64::max)
}

fn reach(b: &ModelBox) -> DVec3 {
    b.axes[0].abs() * b.half.x + b.axes[1].abs() * b.half.y + b.axes[2].abs() * b.half.z
}

/// Boxes by the cells of space they lie in.
#[derive(Default)]
struct Grid(HashMap<IVec3, Vec<u32>>);

impl Grid {
    const CELL: f64 = 2.0;
    fn cells(b: &ModelBox, more: f64) -> impl Iterator<Item = IVec3> + use<> {
        let r = reach(b) + DVec3::splat(more);
        let (lo, hi) = (
            ((b.center - r) / Self::CELL).floor().as_ivec3(),
            ((b.center + r) / Self::CELL).floor().as_ivec3(),
        );
        (lo.x..=hi.x).flat_map(move |x| {
            (lo.y..=hi.y).flat_map(move |y| (lo.z..=hi.z).map(move |z| IVec3::new(x, y, z)))
        })
    }
    fn enter(&mut self, i: u32, b: &ModelBox) {
        for c in Self::cells(b, 0.0) {
            self.0.entry(c).or_default().push(i);
        }
    }
    /// Everything that may lie within `more` of a box; some twice.
    fn near<'a>(&'a self, b: &'a ModelBox, more: f64) -> impl Iterator<Item = u32> + 'a {
        Self::cells(b, more)
            .filter_map(|c| self.0.get(&c))
            .flatten()
            .copied()
    }
}

impl Structure {
    #[must_use]
    pub fn of(m: &BuildingModel) -> Self {
        let boxes = m.boxes();
        let foot = |b: &ModelBox| b.center.y - reach(b).y;
        let ground = boxes
            .iter()
            .filter(|b| b.bears)
            .map(foot)
            .fold(f64::INFINITY, f64::min)
            .max(0.0);
        let mut held = vec![Held::Not; boxes.len()];
        let mut bearing = Grid::default();
        for (i, b) in boxes.iter().enumerate().filter(|(_, b)| b.bears) {
            bearing.enter(i as u32, b);
        }
        // between two pieces that both have contacts, only those count; else their boxes decide
        let mut told: HashMap<u32, Vec<u32>> = HashMap::new();
        for c in &m.contacts {
            told.entry(c.a).or_default().push(c.b);
            told.entry(c.b).or_default().push(c.a);
        }
        let mut open: Vec<u32> = Vec::new();
        for (i, _) in boxes
            .iter()
            .enumerate()
            .filter(|(_, b)| b.bears && foot(b) <= ground + FOOT)
        {
            held[i] = Held::Stands;
            open.push(i as u32);
        }
        while let Some(i) = open.pop() {
            let b = &boxes[i as usize];
            let known = told.contains_key(&i);
            let touching = bearing
                .near(b, TOUCH)
                .filter(|&j| !(known && told.contains_key(&j)))
                .filter(|&j| held[j as usize] == Held::Not && gap(b, &boxes[j as usize]) <= TOUCH);
            let mut next: Vec<u32> = touching.collect();
            next.extend(
                told.get(&i)
                    .into_iter()
                    .flatten()
                    .filter(|&&j| boxes[j as usize].bears && held[j as usize] == Held::Not),
            );
            for j in next {
                if held[j as usize] == Held::Not {
                    held[j as usize] = Held::Bears;
                    open.push(j);
                }
            }
        }
        // hung pieces, ring by ring from the structure outwards, each on the nearest that is held
        let mut grid = Grid::default();
        for (i, b) in boxes
            .iter()
            .enumerate()
            .filter(|(i, _)| held[*i] != Held::Not)
        {
            grid.enter(i as u32, b);
        }
        let mut loose: Vec<u32> = (0..boxes.len() as u32)
            .filter(|&i| !boxes[i as usize].bears)
            .collect();
        loop {
            let mut next = Grid::default();
            let before = loose.len();
            loose.retain(|&i| {
                let b = &boxes[i as usize];
                // of all that are as near, the one whose middle is nearest
                let score = |j: u32| {
                    (
                        gap(b, &boxes[j as usize]).max(0.0),
                        boxes[j as usize].center.distance(b.center),
                    )
                };
                let best = grid
                    .near(b, HANG)
                    .map(|j| (score(j), j))
                    .filter(|s| s.0.0 <= HANG);
                let Some((_, j)) =
                    best.min_by(|a, b| a.0.0.total_cmp(&b.0.0).then(a.0.1.total_cmp(&b.0.1)))
                else {
                    return true;
                };
                held[i as usize] = Held::On(j);
                next.enter(i, b);
                false
            });
            if loose.len() == before {
                break;
            }
            grid = next;
        }
        Self {
            boxes,
            held,
            ground,
        }
    }
}

/// Cubic metres that each shape encloses at its finest level, before a piece scales it.
#[must_use]
pub fn volumes(m: &BuildingModel) -> Vec<f64> {
    let one = |s: &crate::building_model::ModelShape| {
        let Some(l) = s.lods.first() else { return 0.0 };
        let v = |i: u32| DVec3::from(l.mesh.vertices[i as usize].pos.map(f64::from)) - s.lo;
        l.mesh
            .indices
            .chunks_exact(3)
            .map(|t| v(t[0]).dot(v(t[1]).cross(v(t[2]))) / 6.0)
            .sum::<f64>()
    };
    m.shapes.iter().map(one).collect()
}

/// Share of a shape's edges that lack the triangle on their other side; 0 for a closed solid.
#[must_use]
pub fn open_edges(m: &crate::building_pieces::PieceMesh) -> f64 {
    let at = |i: u32| {
        m.vertices[i as usize]
            .pos
            .map(|x| (f64::from(x) * 1.0e4).round() as i64)
    };
    let mut edges: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
    for t in m.indices.chunks_exact(3) {
        let p = [at(t[0]), at(t[1]), at(t[2])];
        if p[0] == p[1] || p[1] == p[2] || p[2] == p[0] {
            continue;
        }
        for (a, b) in [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])] {
            if a < b {
                *edges.entry((a, b)).or_default() += 1
            } else {
                *edges.entry((b, a)).or_default() -= 1
            }
        }
    }
    edges.values().filter(|n| **n != 0).count() as f64 / edges.len().max(1) as f64
}

/// What the check found.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Findings {
    pub pieces: usize,
    pub bearing: usize,
    /// Shapes that are used and not closed.
    pub open_shapes: Vec<u32>,
    /// Bearing pieces that nothing joins to the ground.
    pub floating: Vec<u32>,
    /// Hung pieces with nothing near them that is held.
    pub adrift: Vec<u32>,
    /// Pieces whose storey does not exist.
    pub no_storey: usize,
    /// Bearing pieces longer than 14 m in two directions: a storey or a floor in one lump.
    pub lumps: Vec<u32>,
    /// Stone, brick and earth that bears nothing, in m3, and all that bears.
    pub idle_stone: f64,
    pub bearing_volume: f64,
}

impl Findings {
    #[must_use]
    pub fn of(m: &BuildingModel) -> Self {
        let s = Structure::of(m);
        let mut used = vec![false; m.shapes.len()];
        for p in &m.pieces {
            used[p.shape as usize] = true;
        }
        let which = |f: &dyn Fn(usize) -> bool| {
            (0..m.pieces.len())
                .filter(|&i| f(i))
                .map(|i| i as u32)
                .collect::<Vec<u32>>()
        };
        // a sharp corner may be welded a hair apart
        let open = |k: usize| {
            used[k]
                && m.shapes[k]
                    .lods
                    .first()
                    .is_none_or(|l| open_edges(&l.mesh) > 0.01)
        };
        let inside = volumes(m);
        let (mut idle_stone, mut bearing_volume) = (0.0, 0.0);
        for (p, b) in m.pieces.iter().zip(&s.boxes) {
            let col = |k: usize| {
                DVec3::new(
                    f64::from(p.m[0][k]),
                    f64::from(p.m[1][k]),
                    f64::from(p.m[2][k]),
                )
            };
            let v = (inside[p.shape as usize] * col(0).dot(col(1).cross(col(2)))).abs();
            if b.bears {
                bearing_volume += v;
            } else if matches!(
                b.stuff,
                Stuff::Marble
                    | Stuff::Limestone
                    | Stuff::Travertine
                    | Stuff::Sandstone
                    | Stuff::Granite
                    | Stuff::Brick
                    | Stuff::Adobe
                    | Stuff::Earth
            ) {
                idle_stone += v;
            }
        }
        Self {
            idle_stone,
            bearing_volume,
            pieces: m.pieces.len(),
            bearing: s.boxes.iter().filter(|b| b.bears).count(),
            open_shapes: (0..m.shapes.len())
                .filter(|&k| open(k))
                .map(|k| k as u32)
                .collect(),
            floating: which(&|i| s.boxes[i].bears && s.held[i] == Held::Not),
            adrift: which(&|i| !s.boxes[i].bears && s.held[i] == Held::Not),
            no_storey: m
                .pieces
                .iter()
                .filter(|p| usize::from(p.storey) >= m.storeys.len())
                .count(),
            lumps: which(&|i| {
                let mut h = s.boxes[i].half.to_array();
                h.sort_by(f64::total_cmp);
                s.boxes[i].bears && h[1] > 7.0
            }),
        }
    }

    /// Every broken rule in plain words; empty when the model can be demolished.
    #[must_use]
    pub fn faults(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut say = |bad: bool, text: String| {
            if bad {
                out.push(text);
            }
        };
        let first = |v: &[u32]| {
            v.iter()
                .take(3)
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        say(self.bearing == 0, "no piece bears load".into());
        say(
            !self.open_shapes.is_empty(),
            format!(
                "{} shapes are not closed solids (shape {})",
                self.open_shapes.len(),
                first(&self.open_shapes)
            ),
        );
        say(
            !self.floating.is_empty(),
            format!(
                "{} bearing pieces have no way down to the ground (piece {})",
                self.floating.len(),
                first(&self.floating)
            ),
        );
        say(
            !self.adrift.is_empty(),
            format!(
                "{} pieces hang in the air (piece {})",
                self.adrift.len(),
                first(&self.adrift)
            ),
        );
        say(
            self.no_storey > 0,
            format!("{} pieces have no storey", self.no_storey),
        );
        say(
            !self.lumps.is_empty(),
            format!(
                "{} bearing pieces are lumps over 14 m wide (piece {})",
                self.lumps.len(),
                first(&self.lumps)
            ),
        );
        say(
            self.bearing > MOST_BEARING,
            format!("{} bearing pieces, more than {MOST_BEARING}", self.bearing),
        );
        say(
            self.pieces > MOST,
            format!("{} pieces, more than {MOST}", self.pieces),
        );
        out
    }

    /// What looks odd and may still be right.
    #[must_use]
    pub fn hints(&self) -> Vec<String> {
        // the skin of a steel tower is less than its frame and floors
        let idle = self.bearing > 0 && self.idle_stone > self.bearing_volume;
        idle.then(|| format!("more stone and brick hangs ({:.0} m3) than all that bears load ({:.0} m3): do the walls carry the house? Then they need bears = true", self.idle_stone, self.bearing_volume)).into_iter().collect()
    }
}

/// The test for a recipe: `demolishable(&model).unwrap()`.
///
/// # Errors
/// Every broken rule, one a line.
pub fn demolishable(m: &BuildingModel) -> Result<Findings, String> {
    let f = Findings::of(m);
    let faults = f.faults();
    if faults.is_empty() {
        Ok(f)
    } else {
        Err(faults.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_model::Storey;

    /// Two posts, a beam on them and a pane hung before it.
    fn gate(pane_at: f64, beam_at: f64) -> BuildingModel {
        let mut m = BuildingModel {
            bears: true,
            ..Default::default()
        };
        m.storeys.push(Storey {
            outline: vec![],
            holes: vec![],
            elevation: 0.0,
            height: 3.0,
        });
        for x in [0.0, 3.0] {
            m.block(
                DVec3::new(x, 0.0, 0.0),
                DVec3::new(x + 0.3, 3.0, 0.3),
                0.01,
                Stuff::Steel,
            );
        }
        m.block(
            DVec3::new(0.0, beam_at, 0.0),
            DVec3::new(3.3, beam_at + 0.3, 0.3),
            0.01,
            Stuff::Steel,
        );
        m.bears = false;
        m.block(
            DVec3::new(1.0, 2.0, pane_at),
            DVec3::new(2.0, 3.2, pane_at + 0.02),
            0.002,
            Stuff::Glass,
        );
        m
    }

    #[test]
    fn a_gate_can_be_demolished() {
        let f = demolishable(&gate(0.35, 3.002)).unwrap();
        assert_eq!((f.pieces, f.bearing), (4, 3));
        assert_eq!(
            Structure::of(&gate(0.35, 3.0)).held,
            [Held::Stands, Held::Stands, Held::Bears, Held::On(2)]
        );
        let v = volumes(&gate(0.35, 3.0));
        assert!(
            (v[0] - 0.27).abs() < 0.01,
            "a post holds its volume: {}",
            v[0]
        );
    }

    #[test]
    fn what_floats_is_found() {
        let f = Findings::of(&gate(0.35, 3.1));
        assert_eq!(
            (f.floating.as_slice(), f.adrift.len()),
            ([2].as_slice(), 1),
            "the beam hangs over its posts, and the pane with it"
        );
        assert_eq!(Findings::of(&gate(0.9, 3.0)).adrift, [3]);
        let mut open = gate(0.35, 3.0);
        open.shapes[0].lods[0].mesh.indices.truncate(30);
        assert!(demolishable(&open).unwrap_err().contains("not closed"));
    }
    #[test]
    fn a_stone_house_needs_walls_that_bear() {
        let mut m = gate(0.35, 3.0);
        m.block(
            DVec3::new(0.0, 0.0, 0.5),
            DVec3::new(3.0, 3.0, 1.0),
            0.01,
            Stuff::Limestone,
        );
        assert_eq!(Findings::of(&m).hints().len(), 1);
        m.pieces.last_mut().unwrap().bears = true;
        assert!(Findings::of(&m).hints().is_empty());
    }
}
