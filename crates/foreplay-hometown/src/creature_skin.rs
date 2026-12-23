// SPDX-License-Identifier: MPL-2.0
//! The giant as one closed skin of triangles that follows its bones, for renderers that draw
//! meshes. The round cones melt into each other as in `creature.wgsl`; plates and the cracks
//! between them are modelled.

use std::collections::HashMap;
use std::f32::consts::TAU;

use bevy_math::{IVec3, Quat, UVec3, Vec3};

use crate::creature::{Bone, Hide};

/// Cells along one side of a block that is looked at as a whole.
const BLOCK: i32 = 8;

/// A point of the skin, held by up to four bones.
#[derive(Clone, Debug)]
struct Held {
    bones: [u16; 4],
    weights: [f32; 4],
    /// Its place and the way it looks, in the axes of each bone.
    at: [Vec3; 4],
    out: [Vec3; 4],
}

/// See the module's words.
#[derive(Clone, Debug)]
pub struct CreatureSkin {
    held: Vec<Held>,
    pub indices: Vec<u32>,
    /// What each point is covered with, and how deep in a crack it lies, 0 to 1.
    pub cover: Vec<(Hide, f32)>,
    rest: Vec<Vec3>,
    /// How each bone is turned now, and the way the whole body faces.
    turns: Vec<Quat>,
    heading: f32,
}

fn cone(p: Vec3, b: &Bone) -> f32 {
    let ab = b.b - b.a;
    let h = ((p - b.a).dot(ab) / ab.length_squared().max(1e-5)).clamp(0.0, 1.0);
    p.distance(b.a + ab * h) - (b.ra + (b.rb - b.ra) * h)
}

fn field(p: Vec3, bones: &[(usize, Bone)]) -> f32 {
    let (mut hide, mut hard) = (1e3f32, 1e3f32);
    for (_, b) in bones {
        let d = cone(p, b);
        if b.hide == Hide::Plates {
            // muscles run into each other, thin ones with a sharper crease
            let soft = (0.42 * b.ra.max(b.rb)).clamp(0.13, 0.5);
            let h = (soft - (hide - d).abs()).max(0.0) / soft;
            hide = hide.min(d) - h * h * soft * 0.25;
        } else {
            hard = hard.min(d);
        }
    }
    hide.min(hard)
}

fn chance(x: i32, y: i32, k: i32) -> f32 {
    let mut h = (x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ k.wrapping_mul(83_492_791)) as u32;
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    (h ^ (h >> 15)) as f32 / u32::MAX as f32
}

/// Height of the plates on hide or the rings on horn, and how deep in a crack a place is.
fn plates(p: Vec3, bones: &[(usize, Bone)]) -> (f32, f32) {
    let Some(&(k, b)) = bones.iter().min_by(|a, b| cone(p, &a.1).total_cmp(&cone(p, &b.1))) else { return (0.0, 0.0) };
    let axis = (b.b - b.a).normalize_or(Vec3::Z);
    let side = axis.any_orthonormal_vector();
    let q = p - b.a;
    let (along, turn) = (q.dot(axis), q.dot(axis.cross(side)).atan2(q.dot(side)));
    match b.hide {
        Hide::Glow => (0.0, 0.0),
        Hide::Horn => {
            let ring = (along * 26.0 + turn.sin() * 0.8).sin();
            (0.02 * ring, 0.5 - 0.5 * ring)
        }
        Hide::Plates => {
            let around = (b.ra.max(0.2) * 13.0).round().max(5.0);
            let (x, y) = (turn / TAU * around, along * 2.0 + 0.35 * (turn * 2.0).sin());
            let (mut f1, mut f2) = (9.0f32, 9.0f32);
            for j in -1..=1 {
                for i in -1..=1 {
                    let (cx, cy) = (x.floor() as i32 + i, y.floor() as i32 + j);
                    let own = cx.rem_euclid(around as i32);
                    let r = |s| 0.2 + 0.6 * chance(own, cy, k as i32 * 2 + s);
                    let d = (cx as f32 + r(0) - x).hypot(cy as f32 + r(1) - y);
                    if d < f1 {
                        (f1, f2) = (d, f1);
                    } else {
                        f2 = f2.min(d);
                    }
                }
            }
            let t = ((f2 - f1 - 0.01) / 0.18).clamp(0.0, 1.0);
            let edge = t * t * (3.0 - 2.0 * t);
            (0.05 * edge * (1.0 - 0.5 * f1), 1.0 - edge)
        }
    }
}

impl CreatureSkin {
    /// Covers a creature in the pose its bones have now with triangles about `cell` metres wide.
    /// `heading` is the way it faces, as in its pose.
    #[must_use]
    pub fn new(bones: &[Bone], heading: f32, cell: f32) -> Self {
        let whole = cell * BLOCK as f32;
        // blocks that the skin can pass through, with the bones near each
        let mut near: HashMap<IVec3, Vec<(usize, Bone)>> = HashMap::new();
        for (i, b) in bones.iter().enumerate() {
            let r = b.ra.max(b.rb) + 0.6;
            let (lo, hi) = ((b.a.min(b.b) - r) / whole, (b.a.max(b.b) + r) / whole);
            let (lo, hi) = (lo.floor().as_ivec3(), hi.floor().as_ivec3());
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        let c = IVec3::new(x, y, z);
                        if cone((c.as_vec3() + 0.5) * whole, b) < whole * 0.87 + 0.6 {
                            near.entry(c).or_default().push((i, *b));
                        }
                    }
                }
            }
        }
        near.retain(|c, b| field((c.as_vec3() + 0.5) * whole, b).abs() < whole * 0.87 + 0.35);

        // the height above the skin at the corners of all cells, a block and one more layer at a time
        let side = BLOCK + 1;
        let index = |c: IVec3| (c.x + side * (c.y + side * c.z)) as usize;
        let mut points: HashMap<IVec3, u32> = HashMap::new();
        let mut rest: Vec<Vec3> = Vec::new();
        let mut owners: Vec<IVec3> = Vec::new();
        let mut edges: Vec<(IVec3, usize, bool)> = Vec::new();
        let mut order: Vec<IVec3> = near.keys().copied().collect();
        order.sort_unstable_by_key(|c| c.to_array());
        let jobs = std::thread::available_parallelism().map_or(4, usize::from);
        let done: Vec<Vec<(IVec3, Vec<f32>)>> = std::thread::scope(|s| {
            let near = &near;
            let work: Vec<_> = order
                .chunks(order.len().div_ceil(jobs).max(1))
                .map(|blocks| {
                    s.spawn(move || {
                        let one = |&b: &IVec3| {
                            let mut v = Vec::with_capacity((side * side * side) as usize);
                            for z in 0..side {
                                for y in 0..side {
                                    for x in 0..side {
                                        let p = (b * BLOCK + IVec3::new(x, y, z)).as_vec3() * cell;
                                        let d = field(p, &near[&b]);
                                        // plates only matter at the skin
                                        v.push(if d.abs() < 0.2 { d - plates(p, &near[&b]).0 } else { d });
                                    }
                                }
                            }
                            (b, v)
                        };
                        blocks.iter().map(one).collect()
                    })
                })
                .collect();
            work.into_iter().map(|w| w.join().expect("measuring the creature")).collect()
        });
        for (b, v) in done.iter().flatten() {
            for z in 0..BLOCK {
                for y in 0..BLOCK {
                    for x in 0..BLOCK {
                        let c = IVec3::new(x, y, z);
                        let at = |o: IVec3| v[index(c + o)];
                        // one point in each cell the skin passes through
                        let mut sum = (Vec3::ZERO, 0.0);
                        for a in 0..3 {
                            for k in 0..4 {
                                let mut o = IVec3::ZERO;
                                o[(a + 1) % 3] = k & 1;
                                o[(a + 2) % 3] = k >> 1;
                                let mut e = o;
                                e[a] = 1;
                                let (d, f) = (at(o), at(e));
                                if (d < 0.0) != (f < 0.0) {
                                    sum.0 += o.as_vec3().lerp(e.as_vec3(), d / (d - f));
                                    sum.1 += 1.0;
                                }
                            }
                            let mut e = IVec3::ZERO;
                            e[a] = 1;
                            if (at(IVec3::ZERO) < 0.0) != (at(e) < 0.0) {
                                edges.push((*b * BLOCK + c, a, at(IVec3::ZERO) < 0.0));
                            }
                        }
                        if sum.1 > 0.0 {
                            points.insert(*b * BLOCK + c, rest.len() as u32);
                            rest.push(((*b * BLOCK + c).as_vec3() + sum.0 / sum.1) * cell);
                            owners.push(*b);
                        }
                    }
                }
            }
        }
        let mut indices = Vec::with_capacity(edges.len() * 6);
        for (c, a, inside) in edges {
            let (mut u, mut v) = (IVec3::ZERO, IVec3::ZERO);
            u[(a + 1) % 3] = 1;
            v[(a + 2) % 3] = 1;
            let q = [c - u - v, c - v, c, c - u].map(|c| points.get(&c).copied());
            let [Some(p), Some(q), Some(r), Some(s)] = q else { continue };
            indices.extend(if inside { [p, q, r, p, r, s] } else { [p, r, q, p, s, r] });
        }

        let turns: Vec<Quat> = bones.iter().map(|b| Quat::from_rotation_arc(Vec3::Z, (b.b - b.a).normalize_or(Vec3::Z))).collect();
        let mut cover = Vec::with_capacity(rest.len());
        let held = rest
            .iter()
            .zip(&owners)
            .map(|(&p, o)| {
                let near = &near[o];
                let skin = |p: Vec3| field(p, near) - plates(p, near).0;
                let e = cell * 0.4;
                let n = Vec3::new(skin(p + Vec3::X * e) - skin(p - Vec3::X * e), skin(p + Vec3::Y * e) - skin(p - Vec3::Y * e), skin(p + Vec3::Z * e) - skin(p - Vec3::Z * e)).normalize_or(Vec3::Z);
                let mut by: Vec<(f32, usize)> = near.iter().map(|(i, b)| (cone(p, b), *i)).collect();
                by.sort_by(|a, b| a.0.total_cmp(&b.0));
                let hide = bones[by[0].1].hide;
                cover.push((hide, plates(p, near).1));
                // horn is stiff; hide stretches between the bones under it
                let most = if hide == Hide::Plates { 4 } else { 1 };
                let mut h = Held { bones: [0; 4], weights: [0.0; 4], at: [Vec3::ZERO; 4], out: [Vec3::ZERO; 4] };
                for (k, &(d, i)) in by.iter().filter(|(_, i)| bones[*i].hide == hide).take(most).enumerate() {
                    let back = turns[i].inverse();
                    h.bones[k] = i as u16;
                    h.weights[k] = (-(d - by[0].0) / 0.10).exp();
                    h.at[k] = back * (p - bones[i].a.midpoint(bones[i].b));
                    h.out[k] = back * n;
                }
                let sum: f32 = h.weights.iter().sum();
                h.weights = h.weights.map(|w| w / sum);
                h
            })
            .collect();
        Self { held, indices, cover, rest, turns, heading }
    }

    /// Points of the skin in the pose it was made in.
    #[must_use]
    pub fn rest(&self) -> &[Vec3] {
        &self.rest
    }

    /// Follows the bones to a new pose; call it for every step, so that no bone turns half round
    /// between two calls. Gives each point's place and the way it looks.
    pub fn follow(&mut self, bones: &[Bone], heading: f32) -> Vec<(Vec3, Vec3)> {
        let body = Quat::from_rotation_z(heading - self.heading);
        self.heading = heading;
        for (t, b) in self.turns.iter_mut().zip(bones) {
            let now = body * *t;
            *t = (Quat::from_rotation_arc((now * Vec3::Z).normalize(), (b.b - b.a).normalize_or(Vec3::Z)) * now).normalize();
        }
        let turns = &self.turns;
        let one = |h: &Held| {
            let mut sum = (Vec3::ZERO, Vec3::ZERO);
            for k in 0..4 {
                if h.weights[k] > 0.0 {
                    let i = usize::from(h.bones[k]);
                    sum.0 += (bones[i].a.midpoint(bones[i].b) + turns[i] * h.at[k]) * h.weights[k];
                    sum.1 += turns[i] * h.out[k] * h.weights[k];
                }
            }
            (sum.0, sum.1.normalize_or(Vec3::Z))
        };
        let jobs = std::thread::available_parallelism().map_or(4, usize::from);
        std::thread::scope(|s| {
            let work: Vec<_> = self.held.chunks(self.held.len().div_ceil(jobs).max(1)).map(|part| s.spawn(move || part.iter().map(one).collect::<Vec<_>>())).collect();
            work.into_iter().flat_map(|w| w.join().expect("moving the skin")).collect()
        })
    }

    /// The triangles as threes of point numbers.
    pub fn triangles(&self) -> impl Iterator<Item = UVec3> + '_ {
        self.indices.chunks_exact(3).map(|t| UVec3::new(t[0], t[1], t[2]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::creature::visit;

    fn volume(s: &CreatureSkin, p: &[Vec3]) -> f32 {
        s.triangles().map(|t| p[t.x as usize].dot(p[t.y as usize].cross(p[t.z as usize]))).sum::<f32>() / 6.0
    }

    #[test]
    fn the_skin_is_closed_and_keeps_its_volume() {
        let pose = visit(0.0, 0.0, 0.0, 8.0);
        let mut s = CreatureSkin::new(&pose.bones(|_| 0.0), pose.heading, 0.12);
        let mut open: HashMap<(u32, u32), i32> = HashMap::new();
        for t in s.triangles() {
            for (a, b) in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] {
                *open.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
            }
        }
        assert_eq!(open.values().filter(|n| **n != 0).count(), 0);
        let first = volume(&s, s.rest());
        println!("{} points, {first:.1} cubic metres", s.rest().len());
        assert!((40.0..200.0).contains(&first), "{first}");
        for k in 1..=560 {
            let pose = visit(k as f32 / 60.0, 0.0, 0.0, 8.0);
            let now = s.follow(&pose.bones(|_| 0.0), pose.heading);
            let p: Vec<Vec3> = now.iter().map(|p| p.0).collect();
            let v = volume(&s, &p);
            assert!((v / first - 1.0).abs() < 0.15, "step {k}: {v:.1} of {first:.1}");
        }
    }
}
