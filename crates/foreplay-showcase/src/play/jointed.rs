//! Models drawn finer than a game needs, made light, with parts that still move.
//!
//! Whatever is drawn through [`Build`] comes as pieces, one for every call.
//! [`Jointed::new`] draws the model at rest and once with each of its joints
//! all the way, sees which pieces a joint moves, and thins every piece
//! without losing its shape. After that only the pieces that move are touched.

use super::things::{Build, Stuff};
use crate::mesh::Mesh;
use bevy_math::Vec3;
use foreplay_crumple::coarse::{coarsen_for_show, Sheets};
use std::sync::Arc;

/// Pieces as they are drawn.
#[derive(Debug, Default)]
pub struct Pieces {
    mesh: Mesh,
    /// Where the points and the corners of each piece begin.
    from: Vec<[usize; 2]>,
}

impl Build for Pieces {
    fn add(&mut self, at: &[Vec3], normals: &[Vec3], colours: &[Vec3], tris: &[[u32; 3]], stuff: Stuff) {
        self.from.push([self.mesh.vertices.len(), self.mesh.indices.len()]);
        self.mesh.add(at, normals, colours, tris, stuff);
    }
}

/// What joints do to one point: which, and how far all the way.
type Push = (u32, u16, Vec3);

/// A light model with joints.
pub struct Jointed {
    /// What never moves.
    pub still: Arc<Mesh>,
    rest: Mesh,
    pushes: Vec<Push>,
}

impl Jointed {
    /// `draw` draws the model with one of its `joints` all the way, or with
    /// none of them. Edges grow to about `size` metres where the surface stays
    /// within `off` of its place.
    pub fn new(joints: usize, size: f32, off: f32, draw: impl Fn(&mut Pieces, Option<usize>)) -> Self {
        let drawn = |joint| {
            let mut p = Pieces::default();
            draw(&mut p, joint);
            p
        };
        let rest = drawn(None);
        let n = rest.mesh.vertices.len();
        let ends = |k: usize| rest.from.get(k + 1).map_or([n, rest.mesh.indices.len()], |f| *f);
        // Per piece: the joints that move it, and where its points go.
        let mut moved: Vec<Vec<(u16, Vec<Vec3>)>> = vec![Vec::new(); rest.from.len()];
        for j in 0..joints {
            let far = drawn(Some(j));
            assert_eq!(far.mesh.vertices.len(), n, "joint {j} changes how the model is drawn");
            for (k, m) in moved.iter_mut().enumerate() {
                let by: Vec<Vec3> = (rest.from[k][0]..ends(k)[0]).map(|i| Vec3::from(far.mesh.vertices[i].pos) - Vec3::from(rest.mesh.vertices[i].pos)).collect();
                if by.iter().any(|d| d.length_squared() > 1e-10) {
                    m.push((j as u16, by));
                }
            }
        }
        let part = (0..rest.from.len()).flat_map(|k| std::iter::repeat_n(k as u32, (ends(k)[1] - rest.from[k][1]) / 3)).collect();
        let fine = Sheets {
            points: rest.mesh.vertices.iter().map(|v| v.pos.into()).collect(),
            tris: rest.mesh.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
            part,
        };
        let light = coarsen_for_show(&fine, size, off);
        // Every point that is left stands for the fine ones around it.
        let count = light.sheets.points.len();
        let mut colour = vec![(Vec3::ZERO, 0.0f32); count];
        let mut like = vec![(f32::MAX, usize::MAX); count];
        for (i, &c) in light.near.iter().enumerate().filter(|(_, c)| **c != u32::MAX) {
            let (v, c) = (&rest.mesh.vertices[i], c as usize);
            colour[c].0 += Vec3::new(v.color[0], v.color[1], v.color[2]);
            colour[c].1 += 1.0;
            let far = light.sheets.points[c].distance_squared(v.pos.into());
            if far < like[c].0 {
                like[c] = (far, i);
            }
        }
        let (mut still, mut moves, mut pushes) = (Mesh::default(), Mesh::default(), Vec::new());
        let mut name = vec![u32::MAX; count];
        for (t, k) in light.sheets.tris.iter().zip(&light.sheets.part) {
            let k = *k as usize;
            let to = if moved[k].is_empty() { &mut still } else { &mut moves };
            for c in t.map(|c| c as usize) {
                if name[c] == u32::MAX {
                    let i = like[c].1;
                    if i == usize::MAX {
                        continue;
                    }
                    name[c] = to.vertices.len() as u32;
                    let tint = colour[c].0 / colour[c].1;
                    to.vertices.push(crate::mesh::Vertex { pos: light.sheets.points[c].into(), color: [tint.x, tint.y, tint.z, 1.0], ..rest.mesh.vertices[i] });
                    pushes.extend(moved[k].iter().map(|(j, by)| (name[c], *j, by[i - rest.from[k][0]])));
                }
            }
            let t = t.map(|c| name[c as usize]);
            if !t.contains(&u32::MAX) {
                to.indices.extend(t);
            }
        }
        Self { still: Arc::new(still), rest: moves, pushes }
    }

    /// The pieces that move, with every joint as far as `how` says: 0 at
    /// rest, 1 all the way.
    pub fn moving(&self, how: impl Fn(usize) -> f32) -> Arc<Mesh> {
        let mut m = self.rest.clone();
        for (i, j, by) in &self.pushes {
            let k = how(usize::from(*j));
            if k != 0.0 {
                let p = &mut m.vertices[*i as usize].pos;
                *p = (Vec3::from(*p) + *by * k).into();
            }
        }
        Arc::new(m)
    }

    pub fn triangles(&self) -> [usize; 2] {
        [&*self.still, &self.rest].map(|m| m.indices.len() / 3)
    }
}
