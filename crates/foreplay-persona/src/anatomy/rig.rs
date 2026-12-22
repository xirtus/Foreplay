// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persona's skeleton and skin weights (`.psrig`, made from Meta's MHR rig by
//! `scripts/persona/mhr_to_psrig.py`), fitted to any body from the shape space,
//! and a small linear-blend poser.
//!
//! MHR's skeleton stops at one ball joint per foot. [`PersonaRig::add_toes`]
//! grows our own toe chains (metatarsophalangeal, proximal and distal
//! interphalangeal joints for all five toes) and moves the ball joint's skin
//! weight onto them, so toes curl, spread and grip one by one.

use bevy_math::{Affine3A, Quat, Vec3};

/// Why a rig file could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RigError {
    /// The file is shorter than its header says.
    Truncated,
    /// Not a `.psrig` file.
    BadMagic,
    /// Unknown version.
    Version(u32),
    /// A parent or skin index is out of range, or parents do not come first.
    BadIndex,
}

impl core::fmt::Display for RigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Truncated => write!(f, "rig file is truncated"),
            Self::BadMagic => write!(f, "not a .psrig file"),
            Self::Version(v) => write!(f, "unknown .psrig version {v}"),
            Self::BadIndex => write!(f, "rig index out of range"),
        }
    }
}

impl std::error::Error for RigError {}

/// Skeleton plus per-vertex skin weights.
#[derive(Debug, Clone, PartialEq)]
pub struct PersonaRig {
    /// Joint names (MHR names, plus our own `l_toe{1..5}_{mtp,pip,dip}`).
    pub names: Vec<String>,
    /// Parent index per joint (`-1` for the root); parents come first.
    pub parents: Vec<i32>,
    /// Rest positions of the joints on the shape-space mean body, metres.
    pub rest: Vec<Vec3>,
    /// Influences per vertex.
    pub influences: usize,
    /// `verts * influences` joint indices.
    pub skin_joint: Vec<u32>,
    /// `verts * influences` weights (each vertex sums to 1).
    pub skin_weight: Vec<f32>,
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], RigError> {
        let end = self.at.checked_add(n).ok_or(RigError::Truncated)?;
        let s = self.b.get(self.at..end).ok_or(RigError::Truncated)?;
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, RigError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn f32(&mut self) -> Result<f32, RigError> {
        Ok(f32::from_bits(self.u32()?))
    }
}

impl PersonaRig {
    /// Reads a `.psrig` file.
    ///
    /// # Errors
    /// Returns a [`RigError`] for a malformed file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, RigError> {
        let mut r = Reader { b: bytes, at: 0 };
        if r.take(4)? != b"PSRG" {
            return Err(RigError::BadMagic);
        }
        let version = r.u32()?;
        if version != 1 {
            return Err(RigError::Version(version));
        }
        let nj = r.u32()? as usize;
        let nv = r.u32()? as usize;
        let k = r.u32()? as usize;
        let mut names = Vec::with_capacity(nj);
        let mut parents = Vec::with_capacity(nj);
        let mut rest = Vec::with_capacity(nj);
        for _ in 0..nj {
            let raw = r.take(32)?;
            let end = raw.iter().position(|&c| c == 0).unwrap_or(32);
            names.push(String::from_utf8_lossy(&raw[..end]).into_owned());
            parents.push(r.u32()? as i32);
            rest.push(Vec3::new(r.f32()?, r.f32()?, r.f32()?));
        }
        let n = nv.checked_mul(k).ok_or(RigError::Truncated)?;
        let mut skin_joint = Vec::with_capacity(n);
        for _ in 0..n {
            skin_joint.push(r.u32()?);
        }
        let mut skin_weight = Vec::with_capacity(n);
        for _ in 0..n {
            skin_weight.push(r.f32()?);
        }
        let rig = Self { names, parents, rest, influences: k, skin_joint, skin_weight };
        rig.check()?;
        Ok(rig)
    }

    fn check(&self) -> Result<(), RigError> {
        let nj = self.names.len();
        let parents_ok = self
            .parents
            .iter()
            .enumerate()
            .all(|(i, &p)| p < 0 || (p as usize) < i);
        let skin_ok = self.skin_joint.iter().all(|&j| (j as usize) < nj);
        if parents_ok && skin_ok && self.skin_joint.len() == self.skin_weight.len() {
            Ok(())
        } else {
            Err(RigError::BadIndex)
        }
    }

    /// Number of skinned vertices.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.skin_joint.len() / self.influences.max(1)
    }

    /// Index of a joint by name.
    #[must_use]
    pub fn joint(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// Weight of joint `j` on vertex `v`.
    #[must_use]
    pub fn weight(&self, v: usize, j: usize) -> f32 {
        let k = self.influences;
        (0..k)
            .filter(|&i| self.skin_joint[v * k + i] as usize == j)
            .map(|i| self.skin_weight[v * k + i])
            .sum()
    }

    /// Joint positions for a body made from the same shape space.
    ///
    /// Each joint moves with the skin it drives: its rest position plus the
    /// weighted mean displacement of its vertices from the mean body. Joints
    /// with no skin of their own (end joints) follow their parent.
    #[must_use]
    pub fn fit_joints(&self, mean: &[Vec3], body: &[Vec3]) -> Vec<Vec3> {
        let nj = self.names.len();
        let mut acc = vec![Vec3::ZERO; nj];
        let mut wsum = vec![0.0_f32; nj];
        let k = self.influences;
        for (v, (m, b)) in mean.iter().zip(body).enumerate() {
            let d = *b - *m;
            for i in 0..k {
                let w = self.skin_weight[v * k + i];
                if w > 0.0 {
                    let j = self.skin_joint[v * k + i] as usize;
                    acc[j] += d * w;
                    wsum[j] += w;
                }
            }
        }
        let mut disp = vec![Vec3::ZERO; nj];
        for j in 0..nj {
            disp[j] = if wsum[j] > 1e-3 {
                acc[j] / wsum[j]
            } else if self.parents[j] >= 0 {
                disp[self.parents[j] as usize]
            } else {
                Vec3::ZERO
            };
        }
        self.rest.iter().zip(&disp).map(|(r, d)| *r + *d).collect()
    }

    /// World transforms for local rotations about each joint (axes in the rest
    /// frame, carried along by the parents).
    #[must_use]
    pub fn world_transforms(&self, joints: &[Vec3], local: &[Quat]) -> Vec<Affine3A> {
        let mut out: Vec<Affine3A> = Vec::with_capacity(joints.len());
        for (j, c) in joints.iter().enumerate() {
            let q = local.get(j).copied().unwrap_or(Quat::IDENTITY);
            let own = Affine3A::from_translation(*c)
                * Affine3A::from_quat(q)
                * Affine3A::from_translation(-*c);
            let p = self.parents[j];
            out.push(if p >= 0 { out[p as usize] * own } else { own });
        }
        out
    }

    /// Linear-blend skinning of `body` by joint world transforms.
    #[must_use]
    pub fn skin(&self, body: &[Vec3], world: &[Affine3A]) -> Vec<Vec3> {
        let k = self.influences;
        body.iter()
            .enumerate()
            .map(|(v, p)| {
                let mut o = Vec3::ZERO;
                for i in 0..k {
                    let w = self.skin_weight[v * k + i];
                    if w > 0.0 {
                        o += world[self.skin_joint[v * k + i] as usize].transform_point3(*p) * w;
                    }
                }
                o
            })
            .collect()
    }

    /// Appends a joint and returns its index.
    pub fn push_joint(&mut self, name: &str, parent: usize, rest: Vec3) -> usize {
        self.names.push(name.to_owned());
        self.parents.push(parent as i32);
        self.rest.push(rest);
        self.names.len() - 1
    }

    /// Moves `amount` of vertex `v`'s weight on joint `from` onto joint `to`.
    pub fn move_weight(&mut self, v: usize, from: usize, to: usize, amount: f32) {
        let k = self.influences;
        let slots = v * k..v * k + k;
        let Some(sf) = slots.clone().find(|&s| self.skin_joint[s] as usize == from) else {
            return;
        };
        let moved = amount.min(self.skin_weight[sf]).max(0.0);
        if moved <= 0.0 {
            return;
        }
        let st = slots
            .clone()
            .find(|&s| self.skin_joint[s] as usize == to)
            .or_else(|| slots.clone().find(|&s| self.skin_weight[s] <= 0.0))
            .or_else(|| {
                // Take over the smallest other influence.
                slots
                    .clone()
                    .filter(|&s| s != sf)
                    .min_by(|&a, &b| self.skin_weight[a].total_cmp(&self.skin_weight[b]))
            });
        let Some(st) = st else { return };
        if self.skin_joint[st] as usize != to {
            // Fold the dropped influence into `from` before reusing the slot.
            let dropped = self.skin_weight[st];
            self.skin_weight[sf] += dropped;
            self.skin_joint[st] = to as u32;
            self.skin_weight[st] = 0.0;
        }
        self.skin_weight[sf] -= moved;
        self.skin_weight[st] += moved;
    }
}
