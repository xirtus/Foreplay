// SPDX-License-Identifier: MPL-2.0
//! The giant as one closed skin of triangles that follows its bones, for renderers that draw
//! meshes. The round cones melt into each other as in `creature.wgsl`; plates and the cracks
//! between them are modelled.

use std::f32::consts::TAU;

use bevy_math::{IVec3, Quat, UVec3, Vec3};

use crate::creature::{Bone, Hide};

/// Cells along one side of a block that is looked at as a whole.
const BLOCK: i32 = 8;

#[inline]
fn mix64(mut h: u64) -> u64 {
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[inline]
fn hash_ivec3(c: IVec3) -> usize {
    let h = (c.x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (c.y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (c.z as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    mix64(h) as usize
}

/// Flat open-addressed `IVec3 -> u32` table (`u32::MAX` empty sentinel).
struct IVec3Map {
    table: Vec<u32>,
    keys: Vec<IVec3>,
    vals: Vec<u32>,
    mask: usize,
}

impl IVec3Map {
    fn with_capacity(hint: usize) -> Self {
        let cap = hint.saturating_mul(2).max(64).next_power_of_two();
        Self { table: vec![u32::MAX; cap], keys: Vec::with_capacity(hint), vals: Vec::with_capacity(hint), mask: cap - 1 }
    }

    #[inline]
    fn grow(&mut self) {
        let new_cap = self.table.len() * 2;
        let new_mask = new_cap - 1;
        let mut grown = vec![u32::MAX; new_cap];
        for (i, &k) in self.keys.iter().enumerate() {
            let mut s = hash_ivec3(k) & new_mask;
            while grown[s] != u32::MAX {
                s = (s + 1) & new_mask;
            }
            grown[s] = i as u32;
        }
        self.table = grown;
        self.mask = new_mask;
    }

    #[inline]
    fn insert(&mut self, key: IVec3, val: u32) {
        if self.keys.len() * 3 >= self.table.len() * 2 {
            self.grow();
        }
        let mut s = hash_ivec3(key) & self.mask;
        loop {
            let ci = self.table[s];
            if ci == u32::MAX {
                self.table[s] = self.keys.len() as u32;
                self.keys.push(key);
                self.vals.push(val);
                return;
            }
            if self.keys[ci as usize] == key {
                self.vals[ci as usize] = val;
                return;
            }
            s = (s + 1) & self.mask;
        }
    }

    #[inline]
    fn get(&self, key: IVec3) -> Option<u32> {
        let mut s = hash_ivec3(key) & self.mask;
        loop {
            let ci = self.table[s];
            if ci == u32::MAX {
                return None;
            }
            if self.keys[ci as usize] == key {
                return Some(self.vals[ci as usize]);
            }
            s = (s + 1) & self.mask;
        }
    }
}

/// Precomputed per-bone constants hoisted out of SDF, plate Voronoi, and skin-weight loops.
#[derive(Clone, Copy)]
struct BonePrep {
    a: Vec3,
    ab: Vec3,
    inv_len2: f32,
    ra: f32,
    dr: f32,
    soft: f32,
    inv_soft: f32,
    hide: Hide,
    axis: Vec3,
    side: Vec3,
    cross_side: Vec3,
    around: i32,
    around_f: f32,
    mid: Vec3,
    inv_turn: Quat,
}

impl BonePrep {
    fn new(b: &Bone, turn: Quat) -> Self {
        let ab = b.b - b.a;
        let inv_len2 = 1.0 / ab.length_squared().max(1e-5);
        let soft = (0.42 * b.ra.max(b.rb)).clamp(0.13, 0.5);
        let axis = ab.normalize_or(Vec3::Z);
        let side = axis.any_orthonormal_vector();
        let around_f = (b.ra.max(0.2) * 13.0).round().max(5.0);
        Self {
            a: b.a,
            ab,
            inv_len2,
            ra: b.ra,
            dr: b.rb - b.ra,
            soft,
            inv_soft: 1.0 / soft,
            hide: b.hide,
            axis,
            side,
            cross_side: axis.cross(side),
            around: around_f as i32,
            around_f,
            mid: b.a.midpoint(b.b),
            inv_turn: turn.inverse(),
        }
    }
}

#[inline]
fn cone_p(p: Vec3, b: &BonePrep) -> f32 {
    let pa = p - b.a;
    let h = (pa.dot(b.ab) * b.inv_len2).clamp(0.0, 1.0);
    (pa - b.ab * h).length() - (b.ra + b.dr * h)
}

#[inline]
fn field_p(p: Vec3, preps: &[BonePrep], idxs: &[u16]) -> f32 {
    let (mut hide, mut hard) = (1e3f32, 1e3f32);
    for &i in idxs {
        let b = &preps[usize::from(i)];
        let d = cone_p(p, b);
        if b.hide == Hide::Plates {
            let h = (b.soft - (hide - d).abs()).max(0.0) * b.inv_soft;
            hide = hide.min(d) - h * h * b.soft * 0.25;
        } else {
            hard = hard.min(d);
        }
    }
    hide.min(hard)
}

#[inline]
fn chance(x: i32, y: i32, k: i32) -> f32 {
    let mut h = (x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ k.wrapping_mul(83_492_791)) as u32;
    h = (h ^ (h >> 15)).wrapping_mul(0x2c1b_3c6d);
    h = (h ^ (h >> 12)).wrapping_mul(0x297a_2d39);
    (h ^ (h >> 15)) as f32 * (1.0 / u32::MAX as f32)
}

/// Height of the plates on hide or the rings on horn, and how deep in a crack a place is.
#[inline]
fn plates_p(p: Vec3, preps: &[BonePrep], idxs: &[u16]) -> (f32, f32) {
    let mut best_d = f32::INFINITY;
    let mut best_k = u16::MAX;
    for &i in idxs {
        let d = cone_p(p, &preps[usize::from(i)]);
        if d < best_d {
            best_d = d;
            best_k = i;
        }
    }
    if best_k == u16::MAX {
        return (0.0, 0.0);
    }
    let k = usize::from(best_k);
    let b = &preps[k];
    match b.hide {
        Hide::Glow => (0.0, 0.0),
        Hide::Horn => {
            let q = p - b.a;
            let along = q.dot(b.axis);
            let turn = q.dot(b.cross_side).atan2(q.dot(b.side));
            let ring = (along * 26.0 + turn.sin() * 0.8).sin();
            (0.02 * ring, 0.5 - 0.5 * ring)
        }
        Hide::Plates => {
            let q = p - b.a;
            let along = q.dot(b.axis);
            let turn = q.dot(b.cross_side).atan2(q.dot(b.side));
            let x = turn * (1.0 / TAU) * b.around_f;
            let y = along * 2.0 + 0.35 * (turn * 2.0).sin();
            let fx = x.floor() as i32;
            let fy = y.floor() as i32;
            let base_own = fx.rem_euclid(b.around);
            let k2 = k as i32 * 2;
            let (mut f1_sq, mut f2_sq) = (81.0f32, 81.0f32);
            for j in -1..=1 {
                let cy = fy + j;
                let dy0 = cy as f32 - y;
                for i in -1..=1 {
                    let cx = fx + i;
                    let mut own = base_own + i;
                    if own < 0 {
                        own += b.around;
                    } else if own >= b.around {
                        own -= b.around;
                    }
                    let rx = 0.2 + 0.6 * chance(own, cy, k2);
                    let ry = 0.2 + 0.6 * chance(own, cy, k2 + 1);
                    let dx = cx as f32 + rx - x;
                    let dy = dy0 + ry;
                    let d2 = dx * dx + dy * dy;
                    if d2 < f1_sq {
                        f2_sq = f1_sq;
                        f1_sq = d2;
                    } else if d2 < f2_sq {
                        f2_sq = d2;
                    }
                }
            }
            let f1 = f1_sq.sqrt();
            let f2 = f2_sq.sqrt();
            let t = ((f2 - f1 - 0.01) * (1.0 / 0.18)).clamp(0.0, 1.0);
            let edge = t * t * (3.0 - 2.0 * t);
            (0.05 * edge * (1.0 - 0.5 * f1), 1.0 - edge)
        }
    }
}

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

impl CreatureSkin {
    /// Covers a creature in the pose its bones have now with triangles about `cell` metres wide.
    /// `heading` is the way it faces, as in its pose.
    #[must_use]
    pub fn new(bones: &[Bone], heading: f32, cell: f32) -> Self {
        let turns: Vec<Quat> = bones.iter().map(|b| Quat::from_rotation_arc(Vec3::Z, (b.b - b.a).normalize_or(Vec3::Z))).collect();
        let preps: Vec<BonePrep> = bones.iter().zip(&turns).map(|(b, &t)| BonePrep::new(b, t)).collect();
        let whole = cell * BLOCK as f32;
        // Flat intrusive block -> bone-index lists (zero HashMap, zero per-block Vec of Bone copies).
        let mut block_map = IVec3Map::with_capacity(bones.len() * 8);
        let mut block_head: Vec<u32> = Vec::new();
        let mut link_bone: Vec<u16> = Vec::new();
        let mut link_next: Vec<u32> = Vec::new();
        let cull_r = whole * 0.87 + 0.6;
        for (i, b) in bones.iter().enumerate() {
            let p = &preps[i];
            let r = b.ra.max(b.rb) + 0.6;
            let (lo, hi) = ((b.a.min(b.b) - r) / whole, (b.a.max(b.b) + r) / whole);
            let (lo, hi) = (lo.floor().as_ivec3(), hi.floor().as_ivec3());
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        let c = IVec3::new(x, y, z);
                        if cone_p((c.as_vec3() + 0.5) * whole, p) < cull_r {
                            let bi = match block_map.get(c) {
                                Some(id) => id as usize,
                                None => {
                                    let id = block_head.len() as u32;
                                    block_map.insert(c, id);
                                    block_head.push(u32::MAX);
                                    id as usize
                                }
                            };
                            let node = link_bone.len() as u32;
                            link_bone.push(i as u16);
                            link_next.push(block_head[bi]);
                            block_head[bi] = node;
                        }
                    }
                }
            }
        }
        // Compact surviving surface blocks into a single contiguous bone-index pool in sorted block order.
        let mut active: Vec<(IVec3, u32)> = Vec::with_capacity(block_map.keys.len());
        let mut bone_pool: Vec<u16> = Vec::with_capacity(link_bone.len());
        let mut block_ranges: Vec<(IVec3, u32, u32)> = Vec::new();
        let mut scratch: Vec<u16> = Vec::with_capacity(32);
        let band = whole * 0.87 + 0.35;
        for i in 0..block_map.keys.len() {
            active.push((block_map.keys[i], block_map.vals[i]));
        }
        active.sort_unstable_by_key(|&(c, _)| c.to_array());
        for (c, bi) in active {
            scratch.clear();
            let mut node = block_head[bi as usize];
            while node != u32::MAX {
                scratch.push(link_bone[node as usize]);
                node = link_next[node as usize];
            }
            scratch.reverse(); // preserve insertion order of bones
            if field_p((c.as_vec3() + 0.5) * whole, &preps, &scratch).abs() < band {
                let start = bone_pool.len() as u32;
                bone_pool.extend_from_slice(&scratch);
                block_ranges.push((c, start, scratch.len() as u32));
            }
        }

        // Measure SDF on every active block's 9^3 corners in parallel.
        let side = BLOCK + 1;
        let index = |c: IVec3| (c.x + side * (c.y + side * c.z)) as usize;
        let jobs = std::thread::available_parallelism().map_or(4, usize::from);
        let done: Vec<Vec<(IVec3, u32, Vec<f32>)>> = std::thread::scope(|s| {
            let preps = &preps;
            let bone_pool = &bone_pool;
            let work: Vec<_> = block_ranges
                .chunks(block_ranges.len().div_ceil(jobs).max(1))
                .enumerate()
                .map(|(chunk_i, blocks)| {
                    let base = chunk_i * block_ranges.len().div_ceil(jobs).max(1);
                    s.spawn(move || {
                        blocks
                            .iter()
                            .enumerate()
                            .map(|(off, &(b, start, len))| {
                                let idxs = &bone_pool[start as usize..(start + len) as usize];
                                let mut v = Vec::with_capacity((side * side * side) as usize);
                                let b_base = b * BLOCK;
                                for z in 0..side {
                                    for y in 0..side {
                                        for x in 0..side {
                                            let p = (b_base + IVec3::new(x, y, z)).as_vec3() * cell;
                                            let d = field_p(p, preps, idxs);
                                            v.push(if d.abs() < 0.2 { d - plates_p(p, preps, idxs).0 } else { d });
                                        }
                                    }
                                }
                                (b, (base + off) as u32, v)
                            })
                            .collect()
                    })
                })
                .collect();
            work.into_iter().map(|w| w.join().expect("measuring the creature")).collect()
        });

        let mut points = IVec3Map::with_capacity(block_ranges.len() * 64);
        let mut rest: Vec<Vec3> = Vec::new();
        let mut owners: Vec<u32> = Vec::new();
        let mut edges: Vec<(IVec3, usize, bool)> = Vec::new();
        for (b, range_idx, v) in done.iter().flatten() {
            let b_base = *b * BLOCK;
            for z in 0..BLOCK {
                for y in 0..BLOCK {
                    for x in 0..BLOCK {
                        let c = IVec3::new(x, y, z);
                        let at = |o: IVec3| v[index(c + o)];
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
                                edges.push((b_base + c, a, at(IVec3::ZERO) < 0.0));
                            }
                        }
                        if sum.1 > 0.0 {
                            points.insert(b_base + c, rest.len() as u32);
                            rest.push(((b_base + c).as_vec3() + sum.0 / sum.1) * cell);
                            owners.push(*range_idx);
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
            let [Some(p), Some(q), Some(r), Some(s)] = [c - u - v, c - v, c, c - u].map(|c| points.get(c)) else { continue };
            indices.extend(if inside { [p, q, r, p, r, s] } else { [p, r, q, p, s, r] });
        }

        // Compute normals, cover, and bone weights in parallel (7x plate Voronoi per vertex).
        let e = cell * 0.4;
        let parts: Vec<(Vec<(Hide, f32)>, Vec<Held>)> = std::thread::scope(|s| {
            let preps = &preps;
            let bone_pool = &bone_pool;
            let block_ranges = &block_ranges;
            let chunk = rest.len().div_ceil(jobs).max(1);
            let work: Vec<_> = rest
                .chunks(chunk)
                .zip(owners.chunks(chunk))
                .map(|(rp, op)| {
                    s.spawn(move || {
                        let mut cover_c = Vec::with_capacity(rp.len());
                        let mut held_c = Vec::with_capacity(rp.len());
                        let mut by: Vec<(f32, u16)> = Vec::with_capacity(32);
                        for (&p, &ri) in rp.iter().zip(op) {
                            let (_, start, len) = block_ranges[ri as usize];
                            let idxs = &bone_pool[start as usize..(start + len) as usize];
                            let skin = |pt: Vec3| field_p(pt, preps, idxs) - plates_p(pt, preps, idxs).0;
                            let n = Vec3::new(
                                skin(p + Vec3::X * e) - skin(p - Vec3::X * e),
                                skin(p + Vec3::Y * e) - skin(p - Vec3::Y * e),
                                skin(p + Vec3::Z * e) - skin(p - Vec3::Z * e),
                            )
                            .normalize_or(Vec3::Z);
                            by.clear();
                            for &i in idxs {
                                by.push((cone_p(p, &preps[usize::from(i)]), i));
                            }
                            by.sort_by(|a, b| a.0.total_cmp(&b.0));
                            let hide = preps[usize::from(by[0].1)].hide;
                            cover_c.push((hide, plates_p(p, preps, idxs).1));
                            let most = if hide == Hide::Plates { 4 } else { 1 };
                            let mut h = Held { bones: [0; 4], weights: [0.0; 4], at: [Vec3::ZERO; 4], out: [Vec3::ZERO; 4] };
                            let d0 = by[0].0;
                            for (k, &(d, i)) in by.iter().filter(|(_, i)| preps[usize::from(*i)].hide == hide).take(most).enumerate() {
                                let bp = &preps[usize::from(i)];
                                h.bones[k] = i;
                                h.weights[k] = (-(d - d0) * 10.0).exp();
                                h.at[k] = bp.inv_turn * (p - bp.mid);
                                h.out[k] = bp.inv_turn * n;
                            }
                            let inv_sum = 1.0 / h.weights.iter().sum::<f32>();
                            h.weights = h.weights.map(|w| w * inv_sum);
                            held_c.push(h);
                        }
                        (cover_c, held_c)
                    })
                })
                .collect();
            work.into_iter().map(|w| w.join().expect("weighting the creature")).collect()
        });
        let mut cover = Vec::with_capacity(rest.len());
        let mut held = Vec::with_capacity(rest.len());
        for (c, h) in parts {
            cover.extend(c);
            held.extend(h);
        }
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
        let mut mids = Vec::with_capacity(bones.len());
        for (t, b) in self.turns.iter_mut().zip(bones) {
            let now = body * *t;
            *t = (Quat::from_rotation_arc((now * Vec3::Z).normalize(), (b.b - b.a).normalize_or(Vec3::Z)) * now).normalize();
            mids.push(b.a.midpoint(b.b));
        }
        let turns = &self.turns;
        let mids = &mids;
        let eval = |h: &Held| {
            let mut pos = Vec3::ZERO;
            let mut nrm = Vec3::ZERO;
            for k in 0..4 {
                let w = h.weights[k];
                if w > 0.0 {
                    let i = usize::from(h.bones[k]);
                    pos += (mids[i] + turns[i] * h.at[k]) * w;
                    nrm += turns[i] * h.out[k] * w;
                }
            }
            (pos, nrm.normalize_or(Vec3::Z))
        };
        if self.held.len() < 4096 {
            return self.held.iter().map(eval).collect();
        }
        let jobs = std::thread::available_parallelism().map_or(4, usize::from);
        let chunk = self.held.len().div_ceil(jobs).max(1);
        let parts: Vec<Vec<(Vec3, Vec3)>> = std::thread::scope(|s| {
            let work: Vec<_> = self.held.chunks(chunk).map(|part| s.spawn(move || part.iter().map(eval).collect())).collect();
            work.into_iter().map(|w| w.join().expect("moving the skin")).collect()
        });
        let mut out = Vec::with_capacity(self.held.len());
        for part in parts {
            out.extend(part);
        }
        out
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
        let mut open: std::collections::HashMap<(u32, u32), i32> = std::collections::HashMap::new();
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
