// SPDX-License-Identifier: MPL-2.0
//! Takes the ruler out of a finished house: one smooth field moves boards, tiles, glass and
//! furniture together, by millimetres near the ground and up to a centimetre or two under the
//! roof, so joints stay shut.

use crate::mesh::{HouseMesh, PlantSpot};
use bevy_math::{DVec2, DVec3, Vec3};
use foreplay_rumple::Rumple;
use foreplay_rumple::Mesh;

/// Edges longer than this get more corners, metres. Between two corners this far apart a wave
/// of the field leaves the straight line by less than a tenth of a millimetre.
const EDGE: f64 = 0.9;
/// No single piece is cut into more triangles than about this.
const MOST: usize = 4000;

// the house has Z up, the field Y
fn up(p: Vec3) -> DVec3 {
    DVec3::new(f64::from(p.x), f64::from(p.z), -f64::from(p.y))
}

fn back(p: DVec3) -> Vec3 {
    Vec3::new(p.x as f32, -p.z as f32, p.y as f32)
}

impl HouseMesh {
    /// Lets the house be as crooked as those who built it: `strength` 0.35 for a new one off a
    /// production line, 1 for hand work of 1890. Call it once, when all of it is drawn.
    pub fn never_flat(&mut self, seed: u64, strength: f32) {
        self.divide();
        let (lo, hi) = self
            .positions
            .iter()
            .fold((Vec3::MAX, Vec3::MIN), |r, p| (r.0.min(*p), r.1.max(*p)));
        if lo.x > hi.x {
            return;
        }
        // as long as the house, not the garden, so that the waves suit rooms
        let size = f64::from((hi - lo).max_element()).min(16.0);
        let field = Rumple::new(seed, size, f64::from(strength)).ground(0.0);
        for (p, n) in self.positions.iter_mut().zip(&mut self.normals) {
            let at = up(*p);
            *n = back(field.turn(at, up(*n)));
            *p = back(field.at(at));
        }
        let shift = |p: &mut Vec3| *p = back(field.at(up(*p)));
        for s in &mut self.stains {
            shift(&mut s.a);
            shift(&mut s.b);
        }
        for PlantSpot { at, .. } in &mut self.plants {
            shift(at);
        }
        for m in &mut self.murals {
            shift(&mut m.origin);
        }
    }

    /// Gives pieces with long edges corners in between.
    fn divide(&mut self) {
        let long = |m: &Self, t: &[u32; 3]| {
            let q = t.map(|i| m.positions[i as usize]);
            (0..3).any(|k| f64::from(q[k].distance(q[(k + 1) % 3])) > EDGE)
        };
        let mut whole = vec![true; self.pieces.len()];
        for (t, &p) in self.triangles.iter().zip(&self.piece_of) {
            whole[p as usize] &= !long(self, t);
        }
        let mut of: Vec<Vec<[u32; 3]>> = vec![Vec::new(); self.pieces.len()];
        let (mut triangles, mut piece_of) = (Vec::new(), Vec::new());
        for (t, &p) in self.triangles.iter().zip(&self.piece_of) {
            if whole[p as usize] {
                triangles.push(*t);
                piece_of.push(p);
            } else {
                of[p as usize].push(*t);
            }
        }
        for (p, tris) in of.iter().enumerate().filter(|(_, t)| !t.is_empty()) {
            let mut name = std::collections::HashMap::new();
            let mut m = Mesh::default();
            for t in tris {
                m.tris.push(t.map(|i| {
                    *name.entry(i).or_insert_with(|| {
                        let l = self.local[i as usize].as_dvec3();
                        m.at.push(self.positions[i as usize].as_dvec3());
                        m.normal.push(self.normals[i as usize].as_dvec3());
                        m.uv.push(DVec2::new(l.x, l.y));
                        m.more.push(l.z);
                        m.at.len() as u32 - 1
                    })
                }));
            }
            m.refine(EDGE, MOST);
            let first = self.positions.len() as u32;
            self.positions.extend(m.at.iter().map(|p| p.as_vec3()));
            self.normals.extend(m.normal.iter().map(|n| n.as_vec3()));
            self.local.extend(m.uv.iter().zip(&m.more).map(|(a, z)| Vec3::new(a.x as f32, a.y as f32, *z as f32)));
            triangles.extend(m.tris.iter().map(|t| t.map(|i| i + first)));
            piece_of.resize(triangles.len(), p as u32);
        }
        (self.triangles, self.piece_of) = (triangles, piece_of);
        self.drop_loose();
    }

    /// Leaves out corners that no triangle uses.
    fn drop_loose(&mut self) {
        let mut to = vec![u32::MAX; self.positions.len()];
        let (mut positions, mut normals, mut local) = (Vec::new(), Vec::new(), Vec::new());
        for i in self.triangles.iter_mut().flatten() {
            let k = *i as usize;
            if to[k] == u32::MAX {
                to[k] = positions.len() as u32;
                positions.push(self.positions[k]);
                normals.push(self.normals[k]);
                local.push(self.local[k]);
            }
            *i = to[k];
        }
        (self.positions, self.normals, self.local) = (positions, normals, local);
    }
}

#[cfg(test)]
mod tests {
    use crate::dress::{DressOptions, dress};
    use crate::plan::{HouseBrief, HouseForm, house};
    use foreplay_rumple::Meter;

    #[test]
    fn no_house_is_ruler_straight() {
        for form in [HouseForm::Ranch, HouseForm::Victorian, HouseForm::Shop] {
            let clock = std::time::Instant::now();
            let m = dress(&house(&HouseBrief::new(form)), &DressOptions { plants: false, ..DressOptions::default() });
            let mut meter = Meter::default();
            for (t, &p) in m.triangles.iter().zip(&m.piece_of) {
                meter.add(t.map(|i| super::up(m.positions[i as usize])), m.pieces[p as usize].look as u32);
            }
            let r = meter.read();
            println!("{form:?}: {} triangles, {:.1} % flat, {:?}", m.triangles.len(), 100.0 * r.flat, clock.elapsed());
            assert!(r.flat < 0.02, "{form:?}: {:?}", r.faults(|k| k.to_string()));
        }
    }
}
