// SPDX-License-Identifier: MPL-2.0
//! Finished things (people, cars) in the island's picture: their colours travel in the vertices,
//! at full depth, and far shapes are gathered from the near one without a crack.

use std::collections::HashMap;

use bevy_math::Vec3;
use foreplay_tessera_scatter::{ScatterLod, ScatterVertex};

/// The shader's material for them.
pub const FINISHED: u32 = 60;
/// The same for panes; take it with [`foreplay_tessera_scatter::SEE_THROUGH`].
pub const PANE: u32 = 61;

/// What a part is, as the shader counts them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Of {
    Skin,
    Hair,
    Eye,
    Dull,
    Metal,
    Gloss,
}

/// How much one sees through a pane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pane {
    Clear,
    Smoked,
    Lens,
    /// From afar, where nothing is behind it.
    Shut,
}

/// Clothes, whose dye the shader picks for everybody anew.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cloth {
    Shirt = 2,
    Trousers = 3,
    Shoes = 4,
}

fn point(pos: Vec3, normal: Vec3, uv: [f32; 2], aux: f32) -> ScatterVertex {
    ScatterVertex { pos: pos.to_array(), normal: normal.to_array(), uv, aux }
}

fn coloured(pos: Vec3, normal: Vec3, c: [f32; 3], of: u8) -> ScatterVertex {
    // red and green as they are, blue behind the point of the number that says what it is
    point(pos, normal, [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0)], f32::from(of) + 0.05 + 0.85 * c[2].clamp(0.0, 1.0))
}

pub fn part(pos: Vec3, normal: Vec3, c: [f32; 3], of: Of) -> ScatterVertex {
    coloured(pos, normal, c, of as u8)
}

pub fn pane(pos: Vec3, normal: Vec3, c: [f32; 3], of: Pane) -> ScatterVertex {
    coloured(pos, normal, c, of as u8)
}

pub fn cloth(pos: Vec3, normal: Vec3, of: Cloth) -> ScatterVertex {
    point(pos, normal, [f32::from(of as u8), 0.0], 6.4)
}

/// Lacquer, in every car's own colour.
pub fn lacquer(pos: Vec3, normal: Vec3) -> ScatterVertex {
    point(pos, normal, [5.0, 0.0], 6.4)
}

/// Points and triangles.
#[derive(Clone, Debug, Default)]
pub struct Fine {
    pub vertices: Vec<ScatterVertex>,
    pub indices: Vec<u32>,
}

impl Fine {
    pub fn join(&mut self, vertices: impl IntoIterator<Item = ScatterVertex>, indices: impl IntoIterator<Item = u32>) {
        let n = self.vertices.len() as u32;
        self.vertices.extend(vertices);
        self.indices.extend(indices.into_iter().map(|i| i + n));
    }

    pub fn change(mut self, f: impl Fn(&mut ScatterVertex)) -> Self {
        self.vertices.iter_mut().for_each(f);
        self
    }

    /// Never empty, which the renderer refuses.
    pub fn lod(mut self, min_px: f32) -> ScatterLod {
        if self.indices.is_empty() {
            self.vertices = vec![ScatterVertex::default(); 3];
            self.indices = vec![0, 1, 2];
        }
        ScatterLod { vertices: self.vertices, indices: self.indices, min_px }
    }

    /// One point for each cell (m) and part. Its two sides and its edges keep normals of their
    /// own but share the place, so that nothing opens up between them.
    pub fn thinned(&self, cell: f32) -> Self {
        self.thinned_but(0, cell)
    }

    /// The same with the first `keep` points left where they are, for an edge that another
    /// shape shares.
    pub fn thinned_but(&self, keep: usize, cell: f32) -> Self {
        // what must not run together: another part, or another colour of a car's
        let own = |v: &ScatterVertex| match v.aux as u32 {
            k @ (0 | 1) => k,
            6 => 6 + (v.uv[0] + 0.5) as u32,
            k => k * 1_000_000 + ((v.uv[0] * 63.0) as u32 * 64 + (v.uv[1] * 63.0) as u32) * 64 + (v.aux.fract() * 63.0) as u32,
        };
        let mut places: HashMap<([i32; 3], u32), u32> = HashMap::new();
        let mut kept: HashMap<[u32; 3], u32> = HashMap::new();
        let mut middle: Vec<(Vec3, f32)> = Vec::new();
        let mut points: HashMap<(u32, u8), u32> = HashMap::new();
        // place, normal, red, green, the rest, how many
        let mut sums: Vec<(u32, Vec3, [f32; 3], f32)> = Vec::new();
        let to: Vec<u32> = self
            .vertices
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let (q, n) = (Vec3::from(v.pos), Vec3::from(v.normal));
                let place = if i < keep { kept.entry(v.pos.map(f32::to_bits)).or_insert(u32::MAX) } else { places.entry(((q / cell).floor().as_ivec3().to_array(), own(v))).or_insert(u32::MAX) };
                if *place == u32::MAX {
                    *place = middle.len() as u32;
                    middle.push((Vec3::ZERO, 0.0));
                }
                let place = *place;
                let m = &mut middle[place as usize];
                *m = (m.0 + q, m.1 + 1.0);
                let a = n.abs();
                let k = usize::from(a.y > a.x.max(a.z)) + 2 * usize::from(a.z > a.x.max(a.y));
                let side = 2 * k as u8 + u8::from(n[[0, 1, 2][k.min(2)]] < 0.0);
                let id = *points.entry((place, side)).or_insert_with(|| {
                    sums.push((place, Vec3::ZERO, [0.0; 3], 0.0));
                    sums.len() as u32 - 1
                });
                let s = &mut sums[id as usize];
                s.1 += n;
                for (sum, x) in s.2.iter_mut().zip([v.uv[0], v.uv[1], v.aux]) {
                    *sum += x;
                }
                s.3 += 1.0;
                id
            })
            .collect();
        let vertices = sums
            .iter()
            .map(|&(place, n, c, count)| {
                let (q, many) = middle[place as usize];
                point(q / many, n.normalize_or(Vec3::Y), [c[0] / count, c[1] / count], c[2] / count)
            })
            .collect();
        let at = |i: u32| sums[i as usize].0;
        let indices = self
            .indices
            .chunks_exact(3)
            .map(|t| [0, 1, 2].map(|k| to[t[k] as usize]))
            .filter(|t| at(t[0]) != at(t[1]) && at(t[1]) != at(t[2]) && at(t[0]) != at(t[2]))
            .flatten()
            .collect();
        Self { vertices, indices }
    }
}
