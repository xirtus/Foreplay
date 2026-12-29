// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The motion database: every frame of every clip, re-expressed in the
//! character's own frame (a smoothed ground point + heading under the hips),
//! with a feature row the matcher searches.

use crate::skeleton::{Clip, Globals, Rig, Skeleton, wrap_pi, yaw_quat};
use bevy_math::{Quat, Vec3};

/// Future sample times of the trajectory features, seconds.
pub const FUTURE_S: [f32; 3] = [1.0 / 3.0, 2.0 / 3.0, 1.0];

/// Feature layout and weights (one weight per group).
#[derive(Clone, Copy, Debug)]
pub struct Weights {
    pub foot_pos: f32,
    pub foot_vel: f32,
    pub hips_vel: f32,
    pub traj_pos: f32,
    pub traj_dir: f32,
}

impl Default for Weights {
    fn default() -> Self {
        // Holden's LMM defaults, direction a little stronger so turns commit.
        Self { foot_pos: 0.75, foot_vel: 1.0, hips_vel: 1.0, traj_pos: 1.0, traj_dir: 1.5 }
    }
}

/// Feature dims: feet pos (6), feet vel (6), hips vel (3), traj pos xz (6), traj dir xz (6).
pub const DIMS: usize = 27;
/// Clips with this in their name move some other way than they face.
const SIDEWAYS: &str = "strafe";
/// A match must leave at least this many frames to play (no end-of-clip ping-pong).
pub const MIN_RUNWAY: usize = 10;
/// See [`Database::prefer_steady`]; feature cost.
pub const RELUCTANCE: f32 = 0.5;
const GROUPS: [(usize, usize); 5] = [(0, 6), (6, 12), (12, 15), (15, 21), (21, 27)];

/// One database frame.
#[derive(Clone, Debug)]
pub struct Frame {
    pub clip: usize,
    pub index: usize,
    /// Local rotations; joint 0 is relative to the character frame.
    pub rot: Vec<Quat>,
    /// Hips position in the character frame (height included).
    pub hips: Vec3,
    /// Root motion to the next frame, in this frame's character space.
    pub step_pos: Vec3,
    pub step_yaw: f32,
    /// Foot planted (left, right).
    pub contact: [bool; 2],
    /// Raw (un-normalised) features.
    pub raw: [f32; DIMS],
    /// Frames left before this clip's searchable range ends.
    pub runway: usize,
}

pub struct Database {
    pub skeleton: Skeleton,
    pub rig: Rig,
    pub fps: f32,
    pub names: Vec<String>,
    /// Precomputed `names[c].contains("strafe")` flags (zero string scans in `search`).
    sideways: Vec<bool>,
    pub frames: Vec<Frame>,
    /// Index of the first frame of each clip.
    pub clip_start: Vec<usize>,
    pub mean: [f32; DIMS],
    pub scale: [f32; DIMS],
    pub features: Vec<[f32; DIMS]>,
    pub weights: Weights,
    /// Per clip: extra cost of choosing it (empty = none). The first second
    /// of a stop looks like a steady walk to the search; a small cost keeps
    /// steady walking on the recorded walk.
    pub reluctance: Vec<f32>,
}

/// Gaussian-smoothed per-frame ground point and heading of the hips.
pub(crate) fn ground_track(sk: &Skeleton, clip: &Clip, sigma_frames: f32) -> (Vec<Vec3>, Vec<f32>) {
    track(sk, clip, sigma_frames, None)
}

/// The same with the heading of another joint (`None` = the hips).
fn track(sk: &Skeleton, clip: &Clip, sigma_frames: f32, facing: Option<usize>) -> (Vec<Vec3>, Vec<f32>) {
    let n = clip.len();
    let raw_p: Vec<Vec3> = clip.root.iter().map(|p| Vec3::new(p.x, 0.0, p.z)).collect();
    let raw_d: Vec<Vec3> = clip
        .rot
        .iter()
        .map(|r| {
            let mut q = r[facing.unwrap_or(0)];
            let mut up = facing.and_then(|j| sk.parents[j]);
            while let Some(p) = up {
                q = r[p] * q;
                up = sk.parents[p];
            }
            let f = q * Vec3::Z;
            Vec3::new(f.x, 0.0, f.z).normalize_or_zero()
        })
        .collect();
    let r = (sigma_frames * 3.0).ceil() as isize;
    let mut p = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n as isize {
        let (mut sp, mut sd, mut sw) = (Vec3::ZERO, Vec3::ZERO, 0.0);
        for k in -r..=r {
            let j = (i + k).clamp(0, n as isize - 1) as usize;
            let w = (-(k * k) as f32 / (2.0 * sigma_frames * sigma_frames)).exp();
            sp += raw_p[j] * w;
            sd += raw_d[j] * w;
            sw += w;
        }
        p.push(sp / sw);
        y.push(sd.x.atan2(sd.z));
    }
    (p, y)
}

impl Database {
    /// Build from clips that share one skeleton. Clips named `*strafe*` move
    /// some other way than they face; their heading is the chest's.
    pub fn build(skeleton: Skeleton, clips: &[(String, Clip)], weights: Weights) -> Database {
        Self::try_build(skeleton, clips, weights).expect("valid motion database")
    }

    /// Fallible version of [`Database::build`] rejecting missing legs or empty clips.
    pub fn try_build(
        skeleton: Skeleton,
        clips: &[(String, Clip)],
        weights: Weights,
    ) -> Result<Database, &'static str> {
        let rig = Rig::detect(&skeleton).ok_or("legs not found in skeleton")?;
        if clips.is_empty() {
            return Err("motion database requires at least one clip");
        }
        let fps = clips[0].1.fps;
        if !fps.is_finite() || fps <= 0.0 {
            return Err("motion database fps must be positive and finite");
        }
        let fut: [usize; 3] = FUTURE_S.map(|s| (s * fps).round() as usize);
        // Moving sideways the hips turn along; the chest keeps the heading.
        let chest = skeleton.find(&["Chest"]);
        let mut frames = Vec::new();
        let mut clip_start = Vec::new();
        let mut g = Globals::default();
        for (ci, (name, clip)) in clips.iter().enumerate() {
            let n = clip.len();
            if n == 0 {
                return Err("motion database clip must contain at least one frame");
            }
            if clip.root.len() != clip.rot.len() {
                return Err("motion database clip root/rot length mismatch");
            }
            if clip.rot.iter().any(|r| r.len() != skeleton.len()) {
                return Err("motion database clip joint count does not match skeleton");
            }
            clip_start.push(frames.len());
            let (gp, gy) = track(&skeleton, clip, fps * 0.12, chest.filter(|_| name.contains(SIDEWAYS)));
            // Global joints for every frame.
            let mut gl = Vec::with_capacity(n);
            for f in 0..n {
                skeleton.fk(clip.root[f], &clip.rot[f], &mut g);
                gl.push(g.clone());
            }
            // Floor = low percentile of toe heights (clips may float a little).
            let mut toes: Vec<f32> = gl.iter().flat_map(|g| rig.legs.iter().map(|l| g.pos[l.toe].y.min(g.pos[l.ankle].y)).collect::<Vec<_>>()).collect();
            toes.sort_by(f32::total_cmp);
            let floor = toes.get(toes.len() / 20).copied().unwrap_or(0.0);
            let ankle_rest: Vec<f32> = rig.legs.iter().map(|l| {
                let mut a: Vec<f32> = gl.iter().map(|g| g.pos[l.ankle].y).collect();
                a.sort_by(f32::total_cmp);
                a.get(a.len() / 20).copied().unwrap_or(0.0)
            }).collect();
            for f in 0..n {
                let inv = yaw_quat(gy[f]).inverse();
                let to_local = |p: Vec3| inv * (p - gp[f]);
                let nf = (f + 1).min(n - 1);
                let pf = f.saturating_sub(1);
                let vel = |j: usize| {
                    let d = if nf != f { gl[nf].pos[j] - gl[f].pos[j] } else { gl[f].pos[j] - gl[pf].pos[j] };
                    inv * (d * fps)
                };
                let mut raw = [0.0f32; DIMS];
                for (k, l) in rig.legs.iter().enumerate() {
                    let p = to_local(gl[f].pos[l.ankle]);
                    let v = vel(l.ankle);
                    raw[k * 3..k * 3 + 3].copy_from_slice(&p.to_array());
                    raw[6 + k * 3..6 + k * 3 + 3].copy_from_slice(&v.to_array());
                }
                raw[12..15].copy_from_slice(&vel(rig.hips).to_array());
                for (k, &o) in fut.iter().enumerate() {
                    let t = (f + o).min(n - 1);
                    let p = to_local(gp[t]);
                    let d = yaw_quat(gy[t] - gy[f]) * Vec3::Z;
                    raw[15 + k * 2] = p.x;
                    raw[16 + k * 2] = p.z;
                    raw[21 + k * 2] = d.x;
                    raw[22 + k * 2] = d.z;
                }
                let mut contact = [false; 2];
                for (k, l) in rig.legs.iter().enumerate() {
                    let ankle_low = gl[f].pos[l.ankle].y < ankle_rest[k] + 0.05;
                    let toe_low = gl[f].pos[l.toe].y < floor + 0.05;
                    let slow = vel(l.ankle).length() < 0.45 || vel(l.toe).length() < 0.35;
                    contact[k] = (ankle_low || toe_low) && slow;
                }
                let mut rot = clip.rot[f].clone();
                rot[0] = inv * rot[0];
                frames.push(Frame {
                    clip: ci,
                    index: f,
                    rot,
                    hips: to_local(clip.root[f]),
                    step_pos: inv * (gp[nf] - gp[f]),
                    step_yaw: wrap_pi(gy[nf] - gy[f]),
                    contact,
                    raw,
                    runway: (n - 1).saturating_sub(f + fut[2]),
                });
            }
        }
        let names: Vec<String> = clips.iter().map(|c| c.0.clone()).collect();
        let sideways: Vec<bool> = names.iter().map(|n| n.contains(SIDEWAYS)).collect();
        let mut db = Database {
            skeleton,
            rig,
            fps,
            names,
            sideways,
            frames,
            clip_start,
            mean: [0.0; DIMS],
            scale: [1.0; DIMS],
            features: Vec::new(),
            weights,
            reluctance: Vec::new(),
        };
        db.normalise();
        Ok(db)
    }

    fn normalise(&mut self) {
        let n = self.frames.len().max(1) as f32;
        let mut mean = [0.0f32; DIMS];
        for f in &self.frames {
            for d in 0..DIMS {
                mean[d] += f.raw[d] / n;
            }
        }
        let mut var = [0.0f32; DIMS];
        for f in &self.frames {
            for d in 0..DIMS {
                var[d] += (f.raw[d] - mean[d]).powi(2) / n;
            }
        }
        let w = self.weights;
        let gw = [w.foot_pos, w.foot_vel, w.hips_vel, w.traj_pos, w.traj_dir];
        let mut scale = [1.0f32; DIMS];
        for (gi, &(a, b)) in GROUPS.iter().enumerate() {
            let std = (a..b).map(|d| var[d].sqrt()).sum::<f32>() / (b - a) as f32;
            for s in &mut scale[a..b] {
                *s = gw[gi] / std.max(1e-4);
            }
        }
        self.mean = mean;
        self.scale = scale;
        self.features = self.frames.iter().map(|f| self.norm(&f.raw)).collect();
    }

    pub fn norm(&self, raw: &[f32; DIMS]) -> [f32; DIMS] {
        let mut o = [0.0; DIMS];
        for d in 0..DIMS {
            o[d] = (raw[d] - self.mean[d]) * self.scale[d];
        }
        o
    }

    /// Does this clip move some other way than it faces? (O(1) precomputed flag.)
    #[inline]
    pub fn is_sideways(&self, clip: usize) -> bool {
        self.sideways.get(clip).copied().unwrap_or(false)
    }

    /// Best searchable frame for a normalised query (brute force; a few
    /// thousand rows take microseconds). Returns (frame, cost).
    ///
    /// `sideways` lets in the clips that move some other way than they face.
    /// `allowed` says per clip whether it may be used (empty = all): the
    /// gait the game asked for, a style, a stance.
    pub fn search(&self, q: &[f32; DIMS], allowed: &[bool], sideways: bool) -> (usize, f32) {
        let mut best = (0usize, f32::INFINITY);
        for (clip, &start) in self.clip_start.iter().enumerate() {
            if !allowed.get(clip).copied().unwrap_or(true) || (!sideways && self.is_sideways(clip)) {
                continue;
            }
            let end = self.clip_start.get(clip + 1).copied().unwrap_or(self.frames.len());
            for i in start..end {
                if self.frames[i].runway < MIN_RUNWAY {
                    continue;
                }
                let f = &self.features[i];
                let mut c = self.reluctance_of(i);
                for d in 0..DIMS {
                    let e = f[d] - q[d];
                    c += e * e;
                    if c >= best.1 {
                        break;
                    }
                }
                if c < best.1 {
                    best = (i, c);
                }
            }
        }
        best
    }

    pub fn cost(&self, i: usize, q: &[f32; DIMS]) -> f32 {
        self.reluctance_of(i)
            + (0..DIMS)
                .map(|d| (self.features[i][d] - q[d]).powi(2))
                .sum::<f32>()
    }

    fn reluctance_of(&self, frame: usize) -> f32 {
        self.reluctance
            .get(self.frames[frame].clip)
            .copied()
            .unwrap_or(0.0)
    }

    /// Choose clips for which `special` holds only when they fit clearly
    /// better: starts, stops and turns, as opposed to steady gaits.
    pub fn prefer_steady(&mut self, special: impl Fn(&str) -> bool) {
        self.reluctance = self
            .names
            .iter()
            .map(|n| if special(n) { RELUCTANCE } else { 0.0 })
            .collect();
    }

    pub fn clip_index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// Builds a quantized SoA KD/AABB index ([`QuantizedSoaIndex`](crate::flow_engine::kdtree::QuantizedSoaIndex))
    /// with 1-to-1 clip bitmasks. Returns `Err` if `names.len() > 64` instead of
    /// silently aliasing `clip % 64`; use [`Database::build_index_grouped`] for larger corpora.
    pub fn try_build_index(&self) -> Result<crate::flow_engine::kdtree::QuantizedSoaIndex, &'static str> {
        if self.names.len() > 64 || self.frames.iter().any(|f| f.clip >= 64) {
            return Err("more than 64 clips require explicit grouping via build_index_grouped");
        }
        Ok(self.build_index_grouped(|clip| 1u64 << clip))
    }

    /// Builds a quantized SoA KD/AABB index using `group_fn` to map each clip index
    /// to a 64-bit group bitmask for single-cycle subtree pruning.
    #[must_use]
    pub fn build_index_grouped(
        &self,
        group_fn: impl Fn(usize) -> u64,
    ) -> crate::flow_engine::kdtree::QuantizedSoaIndex {
        crate::flow_engine::kdtree::QuantizedSoaIndex::from_database(self, group_fn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow_engine::{FeatureIndex, SearchQuery};
    use crate::own::{self, Style};

    #[test]
    fn try_build_index_rejects_over_64_clips() {
        let mut db = own::database(&Style::default());
        while db.names.len() <= 64 {
            db.names.push(format!("extra_{}", db.names.len()));
        }
        assert!(db.try_build_index().is_err());
    }

    #[test]
    fn try_build_rejects_empty_and_missing_legs() {
        let sk = own::skeleton();
        assert!(Database::try_build(sk, &[], Weights::default()).is_err());
        let empty_sk = Skeleton {
            names: vec!["Hips".into()],
            parents: vec![None],
            offsets: vec![Vec3::ZERO],
        };
        assert!(Database::try_build(empty_sk, &[], Weights::default()).is_err());
    }

    #[test]
    fn build_index_matches_database_search_without_aliasing() {
        let db = own::database(&Style::default());
        let idx = match db.try_build_index() {
            Ok(idx) => idx,
            Err(_) => db.build_index_grouped(|_| 1u64),
        };
        assert!(!idx.is_empty());

        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_signed = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };

        for i in 0..32 {
            let base = &db.features[(i * 19) % db.features.len()];
            let mut q = *base;
            for v in &mut q {
                *v += next_signed() * 0.25;
            }
            let allow_sw = i % 2 == 0;
            let (_db_frame, db_cost) = db.search(&q, &[], allow_sw);
            let hit = idx.search(&SearchQuery {
                features: q,
                allowed_groups: u64::MAX,
                allow_sideways: allow_sw,
                max_cost: f32::INFINITY,
            });
            assert!(
                (hit.cost - db_cost).abs() <= 1e-5,
                "iter={i} allow_sw={allow_sw}: idx_cost={} db_cost={}",
                hit.cost,
                db_cost
            );
            assert!(db.frames[hit.frame].runway >= MIN_RUNWAY);
        }
    }

    #[test]
    fn build_index_grouped_matches_allowed_subset() {
        let db = own::database(&Style::default());
        let idx = db.build_index_grouped(|clip| if clip % 2 == 0 { 0b01 } else { 0b10 });
        let even_allowed: Vec<bool> = (0..db.names.len()).map(|c| c % 2 == 0).collect();

        for i in 0..16 {
            let q = db.features[(i * 37) % db.features.len()];
            let (_db_frame, db_cost) = db.search(&q, &even_allowed, true);
            let hit = idx.search(&SearchQuery {
                features: q,
                allowed_groups: 0b01,
                allow_sideways: true,
                max_cost: f32::INFINITY,
            });
            assert!(
                (hit.cost - db_cost).abs() <= 1e-5,
                "iter={i}: grouped_cost={} db_cost={}",
                hit.cost,
                db_cost
            );
            assert_eq!(db.frames[hit.frame].clip % 2, 0);
        }
    }
}
