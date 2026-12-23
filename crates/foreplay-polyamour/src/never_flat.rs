// SPDX-License-Identifier: MPL-2.0
//! Takes the ruler out of a building (`foreplay-polyamour::never_flat`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Recipes draw with a ruler; nothing real is that straight. [`BuildingModel::never_flat`] sets the
//! finished model in one smooth field ([`foreplay_rumple::Rumple`]), so that walls wave, floors dip
//! and towers lean by millimetres and centimetres, a little more than in life. Pieces that touch
//! move together, so joints stay closed and the building still stands and still comes apart. Long
//! pieces bend; short ones only move and turn, and go on sharing their mesh. On top of that each
//! piece gets the small push and tilt of the hand that set it.
//!
//! Every landmark gets this without asking ([`crate::landmark_set::Landmark::build`]).
//! [`BuildingModel::flatness`] says what is still too straight.

use crate::building_model::{BuildingModel, ModelShape, Stuff};
use crate::building_pieces::{PieceMesh, PieceVertex};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_rumple::{Mesh, Meter, Reading, Rumple, hand, seed_of, strength_of_year};
use rayon::prelude::*;
use std::borrow::Cow;

/// A piece that would miss the field by more than this at a corner is bent, not just moved.
const MISS: f64 = 0.001;
/// Triangles that bent pieces may add to a model, about; more on one that is rich already or has
/// much surface, never more than three times this.
const ROOM: f64 = 900_000.0;

fn frame(m: &[[f32; 4]; 3]) -> (DMat3, DVec3) {
    let col = |k: usize| DVec3::from([0, 1, 2].map(|r| f64::from(m[r][k])));
    (DMat3::from_cols(col(0), col(1), col(2)), col(3))
}

fn rows(t: DMat3, at: DVec3) -> [[f32; 4]; 3] {
    let c = [t.x_axis, t.y_axis, t.z_axis, at];
    [0, 1, 2].map(|r| c.map(|v| v[r] as f32))
}

/// How far the hand may leave a piece from where it was drawn.
fn slack(stuff: Stuff, bears: bool, thin: f64) -> f64 {
    let most: f64 = match stuff {
        Stuff::Water | Stuff::Dark | Stuff::Earth | Stuff::Leaf | Stuff::Cloth | Stuff::Rope => 0.0,
        // one skin that was poured or spread, not set by hand piece by piece
        Stuff::Stucco | Stuff::Plaster | Stuff::Concrete | Stuff::Mortar => 0.0,
        _ if bears => 0.0012,
        Stuff::Glass
        | Stuff::StainedGlass
        | Stuff::Steel
        | Stuff::PaintedSteel
        | Stuff::Stainless
        | Stuff::Aluminium
        | Stuff::Titanium
        | Stuff::Gilt => 0.0015,
        _ => 0.003,
    };
    most.min(thin * 0.15)
}

/// A piece's mesh where it stands in the building.
fn standing(mesh: &PieceMesh, (t, at): (DMat3, DVec3)) -> Mesh {
    let turn = t.inverse().transpose();
    let of = |f: fn(&PieceVertex) -> [f32; 3]| {
        mesh.vertices
            .iter()
            .map(move |v| DVec3::from(f(v).map(f64::from)))
    };
    Mesh {
        at: of(|v| v.pos).map(|p| t * p + at).collect(),
        normal: of(|v| v.normal)
            .map(|n| (turn * n).normalize_or(DVec3::Y))
            .collect(),
        uv: mesh
            .vertices
            .iter()
            .map(|v| DVec2::from(v.uv.map(f64::from)))
            .collect(),
        more: mesh.vertices.iter().map(|v| f64::from(v.edge)).collect(),
        tris: mesh.indices.as_chunks::<3>().0.to_vec(),
    }
}

/// The same mesh, seen from the frame of the piece.
fn packed(m: &Mesh, (t, at): (DMat3, DVec3)) -> PieceMesh {
    let (back, turn) = (t.inverse(), t.transpose());
    PieceMesh {
        vertices: (0..m.at.len())
            .map(|i| PieceVertex {
                pos: (back * (m.at[i] - at)).as_vec3().to_array(),
                normal: (turn * m.normal[i])
                    .normalize_or(DVec3::Y)
                    .as_vec3()
                    .to_array(),
                uv: m.uv[i].as_vec2().to_array(),
                edge: m.more[i] as f32,
            })
            .collect(),
        indices: m.tris.concat(),
    }
}

impl BuildingModel {
    /// Lets the building be as crooked as its age makes it; `name` picks which way. Call it once,
    /// last; a second call does nothing. The ground is at height 0 and stays there.
    pub fn never_flat(&mut self, name: &str, year: i32) {
        self.rumple(seed_of(name), strength_of_year(year));
    }

    /// The same with a seed and a strength of your own: 0.35 for a new steel tower, 1 for a
    /// medieval church. Returns how many pieces were bent.
    pub fn rumple(&mut self, seed: u64, strength: f64) -> usize {
        let Some((lo, hi)) = self.bounds() else {
            return 0;
        };
        self.set_in(
            &Rumple::new(seed, (hi - lo).max_element(), strength).ground(0.0),
            seed,
            strength,
            None,
        )
    }

    /// [`BuildingModel::rumple`] for one of many buildings in a game: the meshes that pieces get of
    /// their own hold no more than `room` triangles together, the largest faces first. Two models
    /// of the same house, near and far or whole, bend alike when `size` (its longest side) is the same.
    pub fn rumple_within(&mut self, seed: u64, size: f64, strength: f64, room: usize) -> usize {
        self.set_in(
            &Rumple::new(seed, size, strength).ground(0.0),
            seed,
            strength,
            Some(room as f64),
        )
    }

    /// The model as a world shows it: as it is when it was bent before, otherwise set in one field
    /// that is the same for everything, so that parts handed over one by one still fit.
    #[must_use]
    pub fn in_the_world(&self) -> Cow<'_, Self> {
        if self.bent {
            return Cow::Borrowed(self);
        }
        let mut m = self.clone();
        m.set_in(&Rumple::new(1, 45.0, 0.7).ground(0.0), 1, 0.7, None);
        Cow::Owned(m)
    }

    fn set_in(&mut self, field: &Rumple, seed: u64, strength: f64, room: Option<f64>) -> usize {
        if self.bent {
            return 0;
        }
        self.bent = true;
        let boxes = self.boxes();
        // where each piece goes when it only moves and turns, and by how much that misses the field
        let mut moved: Vec<(DMat3, DVec3, f64)> = self
            .pieces
            .par_iter()
            .zip(&boxes)
            .map(|(p, b)| {
                let (t, at) = frame(&p.m);
                if matches!(b.stuff, Stuff::Water) {
                    return (t, at, 0.0);
                }
                let c = b.center;
                // the move, turn and stretch that fits the field best at 27 points of the piece
                let steps: [(DVec3, DVec3); 27] = std::array::from_fn(|i| {
                    let k = DVec3::new(
                        (i % 3) as f64 - 1.0,
                        (i / 3 % 3) as f64 - 1.0,
                        (i / 9) as f64 - 1.0,
                    );
                    let r = k * b.half;
                    (
                        k,
                        field.shift(c + b.axes[0] * r.x + b.axes[1] * r.y + b.axes[2] * r.z),
                    )
                });
                let step = steps.iter().map(|s| s.1).sum::<DVec3>() / 27.0;
                let mut j = DMat3::ZERO;
                for (n, axis) in b.axes.iter().enumerate() {
                    let per = steps.iter().map(|(k, d)| *d * k[n]).sum::<DVec3>()
                        / (18.0 * b.half[n].max(1.0e-3));
                    j += DMat3::from_cols(per * axis.x, per * axis.y, per * axis.z);
                }
                let miss = steps
                    .iter()
                    .map(|(k, d)| {
                        let r = b.axes[0] * (k.x * b.half.x)
                            + b.axes[1] * (k.y * b.half.y)
                            + b.axes[2] * (k.z * b.half.z);
                        (*d - step - j * r).length()
                    })
                    .fold(0.0, f64::max);
                // a hair larger by what it misses, so that no light shows through a joint
                for (axis, half) in b.axes.iter().zip(b.half.to_array()) {
                    let more = *axis * (miss.min(0.0005) / half.max(0.01));
                    j += DMat3::from_cols(more * axis.x, more * axis.y, more * axis.z);
                }
                let a = DMat3::IDENTITY + j;
                (a * t, c + step + a * (at - c), miss)
            })
            .collect();
        // the pieces that need a mesh of their own, those first where it shows most for the fewest
        // triangles: a carved capital used a thousand times goes on sharing its mesh
        let mut uses = vec![0u32; self.shapes.len()];
        for p in &self.pieces {
            uses[p.shape as usize] += 1;
        }
        let fine = field.shortest() * 0.35;
        // piece, longest edge, triangles, how much it shows
        let mut bend: Vec<(usize, f64, f64, f64)> = (0..moved.len())
            .into_par_iter()
            // a large face shows its flatness sooner than a small one
            .filter(|i| {
                moved[*i].2
                    > if boxes[*i].half.length() > 2.2 {
                        MISS * 0.1
                    } else {
                        MISS
                    }
                    && frame(&self.pieces[*i].m).0.determinant().abs() > 1.0e-12
            })
            .filter_map(|i| {
                let p = &self.pieces[i];
                let s = &self.shapes[p.shape as usize];
                let h = boxes[i].half;
                let side = (h.x * h.y).max(h.y * h.z).max(h.z * h.x).sqrt() * 2.0;
                let longest = fine.max((side / 3.0).min(2.5)).max(side / 20.0);
                let has: f64 = s
                    .lods
                    .iter()
                    .map(|l| l.mesh.indices.len() as f64 / 3.0)
                    .sum();
                let will = standing(&s.lods.first()?.mesh, frame(&p.m)).count_at(longest);
                let cost = if uses[p.shape as usize] == 1 {
                    (will - has).max(1.0)
                } else {
                    will.max(has)
                };
                Some((i, longest, cost, moved[i].2 * side * side / cost))
            })
            .collect();
        bend.sort_by(|a, b| b.3.total_cmp(&a.3).then(a.0.cmp(&b.0)));
        let surface: f64 = boxes
            .iter()
            .map(|b| (b.half.x * b.half.y + b.half.y * b.half.z + b.half.z * b.half.x) * 8.0)
            .sum();
        let mut left = room.unwrap_or_else(|| {
            ROOM.max(self.triangles(0) as f64 * 0.08)
                .max(surface * 3.0)
                .min(ROOM * 3.0)
        });
        bend.retain(|b| {
            let fits = b.2 <= left;
            left -= if fits { b.2 } else { 0.0 };
            fits
        });
        let own: Vec<(usize, ModelShape)> = bend
            .par_iter()
            .map(|(i, longest, ..)| {
                let p = &self.pieces[*i];
                let mut s = self.shapes[p.shape as usize].clone();
                let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
                for (k, l) in s.lods.iter_mut().enumerate() {
                    let mut m = standing(&l.mesh, (DMat3::IDENTITY, DVec3::ZERO));
                    m.weld();
                    let (t, at) = frame(&p.m);
                    let turn = t.inverse().transpose();
                    m.at.iter_mut().for_each(|q| *q = t * *q + at);
                    m.normal
                        .iter_mut()
                        .for_each(|n| *n = (turn * *n).normalize_or(DVec3::Y));
                    m.bend(field, *longest, 200_000);
                    l.mesh = packed(&m, (moved[*i].0, moved[*i].1));
                    for v in l.mesh.vertices.iter().filter(|_| k == 0) {
                        let q = DVec3::from(v.pos.map(f64::from));
                        (lo, hi) = (lo.min(q), hi.max(q));
                    }
                }
                if lo.x <= hi.x {
                    (s.lo, s.hi) = (lo, hi);
                }
                (*i, s)
            })
            .collect();
        let count = own.len();
        for (i, s) in own {
            self.pieces[i].shape = self.shapes.len() as u32;
            self.shapes.push(s);
        }
        for (i, (m, b)) in moved.iter_mut().zip(&boxes).enumerate() {
            let (turn, push) = hand(
                seed ^ u64::from(self.pieces[i].seed),
                b.half,
                slack(b.stuff, b.bears, 2.0 * b.half.min_element()) * strength.min(1.0),
            );
            // about the middle of the piece, and never up or down on the ground
            let c = field.at(b.center);
            let low = b
                .axes
                .iter()
                .zip(b.half.to_array())
                .map(|(a, h)| a.y.abs() * h)
                .sum::<f64>();
            let feet = b.center.y - low < 0.05;
            let (turn, push) = if feet {
                (DMat3::IDENTITY, DVec3::new(push.x, 0.0, push.z))
            } else {
                (turn, push)
            };
            self.pieces[i].m = rows(turn * m.0, c + turn * (m.1 - c) + push);
        }
        for c in &mut self.contacts {
            c.normal = field.turn(c.point, c.normal);
            c.point = field.at(c.point);
        }
        self.drop_unused();
        count
    }

    /// Leaves out shapes that no piece uses any more.
    fn drop_unused(&mut self) {
        let mut used = vec![false; self.shapes.len()];
        for p in &self.pieces {
            used[p.shape as usize] = true;
        }
        let mut next = 0;
        let to: Vec<u32> = used
            .iter()
            .map(|u| {
                let k = next;
                next += u32::from(*u);
                k
            })
            .collect();
        for p in &mut self.pieces {
            p.shape = to[p.shape as usize];
        }
        let mut u = used.iter();
        self.shapes.retain(|_| *u.next().unwrap_or(&true));
    }

    /// How much of the model is still ruler-straight.
    pub fn flatness(&self) -> Reading {
        let mut meter = Meter::default();
        for p in &self.pieces {
            let s = &self.shapes[p.shape as usize];
            // still water is level, and nobody sees the dark
            if matches!(s.stuff, Stuff::Water | Stuff::Dark) {
                continue;
            }
            let Some(l) = s.lods.first() else { continue };
            let (t, at) = frame(&p.m);
            let v: Vec<DVec3> = l
                .mesh
                .vertices
                .iter()
                .map(|v| t * DVec3::from(v.pos.map(f64::from)) + at)
                .collect();
            for i in l.mesh.indices.as_chunks::<3>().0 {
                let t = i.map(|i| v[i as usize]);
                // nobody sees the side a building stands on
                if t.iter().any(|p| p.y > 0.1) || (t[1] - t[0]).cross(t[2] - t[0]).y > 0.0 {
                    meter.add(t, s.stuff as u32);
                }
            }
        }
        meter.read()
    }

    /// What is still too straight, in plain words; empty when nothing is.
    pub fn flat_faults(&self) -> Vec<String> {
        let names: std::collections::HashMap<u32, String> = self
            .shapes
            .iter()
            .map(|s| (s.stuff as u32, format!("{:?}", s.stuff)))
            .collect();
        self.flatness()
            .faults(|k| names.get(&k).cloned().unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_contacts::open_edges;
    use crate::landmark_set::landmark;

    /// Same pieces, all closed, joints shut, feet on the ground, and no sheet a ruler lies flush on.
    #[test]
    fn a_landmark_bends_and_can_still_be_demolished() {
        let l = landmark("white_house").unwrap();
        let mut flat = (l.build)().unwrap();
        flat.cut_large(7.0);
        flat.make_solid(0.5);
        let bent = l.build_solid().unwrap();
        assert_eq!(flat.pieces.len(), bent.pieces.len());
        assert!(!flat.flat_faults().is_empty());
        let faults = bent.flat_faults();
        assert!(faults.is_empty(), "{faults:?}");
        crate::demolish::demolishable(&bent).unwrap();
        assert!(
            bent.shapes
                .iter()
                .zip(0..)
                .filter(|(s, _)| open_edges(s) > 0)
                .count()
                == 0
        );
        for (a, b) in flat.boxes().iter().zip(bent.boxes()) {
            assert!(
                a.center.distance(b.center) < 0.12,
                "{} to {}",
                a.center,
                b.center
            );
        }
        let (a, b) = (flat.bounds().unwrap(), bent.bounds().unwrap());
        assert!((a.0.y - b.0.y).abs() < 0.06, "{} {}", a.0.y, b.0.y);
        assert_eq!(bent, l.build_solid().unwrap(), "the same every time");
    }
}
