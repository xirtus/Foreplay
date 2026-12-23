// SPDX-License-Identifier: MPL-2.0
//! Puts one mesh in the field.

use crate::Rumple;
use bevy_math::{DVec2, DVec3};
use std::collections::HashMap;

/// A triangle mesh, corners in metres. `more` holds whatever else a corner carries (texture place,
/// wear); a new corner gets the mean of its two neighbours.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub at: Vec<DVec3>,
    pub normal: Vec<DVec3>,
    pub uv: Vec<DVec2>,
    pub more: Vec<f64>,
    pub tris: Vec<[u32; 3]>,
}

impl Mesh {
    /// Halves every edge longer than `longest`, until none is left or there are more than `most`
    /// triangles. The shape stays the same and closed meshes stay closed.
    pub fn refine(&mut self, longest: f64, most: usize) {
        // corners that are one point but stand apart in the lists must split alike, or the mesh opens
        let mut first: HashMap<[i64; 3], DVec3> = HashMap::new();
        for p in &mut self.at {
            *p = *first.entry(p.to_array().map(|x| (x * 2.0e4).round() as i64)).or_insert(*p);
        }
        for _ in 0..12 {
            if self.tris.len() > most {
                return;
            }
            let mut half: HashMap<(u32, u32), u32> = HashMap::new();
            let mut out = Vec::with_capacity(self.tris.len() * 2);
            for t in std::mem::take(&mut self.tris) {
                let cut = [0, 1, 2].map(|k| {
                    let (a, b) = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
                    let (i, j) = (a as usize, b as usize);
                    (self.at[i].distance_squared(self.at[j]) > longest * longest).then(|| {
                        *half.entry((a, b)).or_insert_with(|| {
                            self.at.push((self.at[i] + self.at[j]) * 0.5);
                            self.normal.push((self.normal[i] + self.normal[j]).normalize_or(self.normal[i]));
                            self.uv.push((self.uv[i] + self.uv[j]) * 0.5);
                            self.more.push((self.more[i] + self.more[j]) * 0.5);
                            self.at.len() as u32 - 1
                        })
                    })
                });
                match cut {
                    [None, None, None] => out.push(t),
                    [Some(x), Some(y), Some(z)] => out.extend([[t[0], x, z], [x, t[1], y], [z, y, t[2]], [x, y, z]]),
                    _ => {
                        // turned so that the first edge is cut and the last is not
                        let k = (0..3).find(|k| cut[*k].is_some() && cut[(k + 2) % 3].is_none()).unwrap_or(0);
                        let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                        match (cut[k], cut[(k + 1) % 3]) {
                            (Some(x), Some(y)) => out.extend([[x, b, y], [a, x, y], [a, y, c]]),
                            (Some(x), None) => out.extend([[a, x, c], [x, b, c]]),
                            _ => out.push(t),
                        }
                    }
                }
            }
            self.tris = out;
            if half.is_empty() {
                return;
            }
        }
    }

    /// About how many triangles [`Mesh::refine`] would leave.
    pub fn count_at(&self, longest: f64) -> f64 {
        self.tris
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| self.at[i as usize]);
                let round = a.distance(b) + b.distance(c) + c.distance(a);
                1.0 + ((b - a).cross(c - a).length() * 3.5 / longest + round) / longest * f64::from(u8::from(round > 2.0 * longest))
            })
            .sum()
    }

    /// Moves the mesh with the field, and gives edges longer than `longest` more corners to follow
    /// it. A third of [`Rumple::shortest`] is as fine as it is worth.
    pub fn bend(&mut self, field: &Rumple, longest: f64, most: usize) {
        self.refine(longest, most);
        for (p, n) in self.at.iter_mut().zip(&mut self.normal) {
            *n = field.turn(*p, *n);
            *p = field.at(*p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slab() -> Mesh {
        let at: Vec<DVec3> = (0..8).map(|i| DVec3::new(f64::from(i & 1) * 8.0, f64::from(i >> 1 & 1) * 0.2, f64::from(i >> 2) * 5.0)).collect();
        let tris = vec![[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]];
        Mesh { normal: vec![DVec3::Y; 8], uv: vec![DVec2::ZERO; 8], more: vec![0.0; 8], at, tris }
    }

    fn volume(m: &Mesh) -> f64 {
        m.tris.iter().map(|t| { let [a, b, c] = t.map(|i| m.at[i as usize]); a.dot(b.cross(c)) / 6.0 }).sum()
    }

    #[test]
    fn a_slab_bends_stays_closed_and_keeps_its_size() {
        let (flat, mut m) = (slab(), slab());
        m.bend(&Rumple::new(3, 20.0, 1.0), 0.4, 100_000);
        let mut sides: HashMap<(u32, u32), i32> = HashMap::new();
        for t in &m.tris {
            for k in 0..3 {
                *sides.entry((t[k], t[(k + 1) % 3])).or_default() += 1;
            }
        }
        assert!(sides.iter().all(|((a, b), n)| *n == 1 && sides.contains_key(&(*b, *a))), "open");
        assert!((volume(&m) / volume(&flat) - 1.0).abs() < 0.02);
        let top: Vec<f64> = m.at.iter().filter(|p| p.y > 0.1).map(|p| p.y).collect();
        let (lo, hi) = top.iter().fold((9.0f64, -9.0f64), |a, y| (a.0.min(*y), a.1.max(*y)));
        assert!(hi - lo > 0.002, "{}", hi - lo);
    }
}
