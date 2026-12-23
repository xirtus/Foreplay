// SPDX-License-Identifier: MPL-2.0
//! Camels and their riders as the race needs them: grown and dressed beforehand, moved live.

use super::super::render::{ThingVertex, Things, kind};
use super::{spread, squeeze};
use bevy_math::{Quat, Vec3};
use foreplay_fauna::{Hide, Plan, Walker, bone};
use foreplay_persona::robe::Sheet;
use foreplay_persona::robe::puppet::Puppet;

/// A camel's skin and saddle on its bones.
#[derive(Clone, Debug)]
pub struct Mount {
    pub seed: u32,
    pub size: f32,
    pub hide: Hide,
    pub uv: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 3]>,
    /// Kind of surface and its tint.
    pub kinds: Vec<[f32; 2]>,
    pub triangles: Vec<[u32; 3]>,
    /// Where the rein is tied, as the camel stands.
    pub chin: Vec3,
}

/// What the race starts from beside the dunes.
#[derive(Clone, Debug)]
pub struct Stable {
    pub mounts: Vec<Mount>,
    /// The rider on the gallop, and sitting still.
    pub rider: Puppet,
    /// From the rider's axes to those of a standing camel of size 1.
    pub seat: Vec3,
    /// Where the hands hold the reins, in the rider's axes.
    pub grips: [Vec3; 2],
}

struct In<'a>(&'a [u8]);

impl In<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let (a, b) = self.0.split_at_checked(n)?;
        self.0 = b;
        Some(a)
    }
    fn word(&mut self) -> Option<u32> {
        self.take(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn num(&mut self) -> Option<f32> {
        self.word().map(f32::from_bits)
    }
    fn vec(&mut self) -> Option<Vec3> {
        Some(Vec3::new(self.num()?, self.num()?, self.num()?))
    }
}

fn word(o: &mut Vec<u8>, v: usize) {
    o.extend((v as u32).to_le_bytes());
}

fn vec(o: &mut Vec<u8>, v: Vec3) {
    v.to_array().iter().for_each(|v| o.extend(v.to_le_bytes()));
}

impl Mount {
    fn bytes(&self, o: &mut Vec<u8>) {
        word(o, self.seed as usize);
        o.extend(self.size.to_le_bytes());
        vec(o, self.chin);
        word(o, self.triangles.len());
        self.triangles.iter().flatten().for_each(|i| o.extend(&i.to_le_bytes()[..3]));
        let all = |f: &dyn Fn(usize) -> f32| (0..self.uv.len()).map(f).collect::<Vec<_>>();
        for k in 0..3 {
            squeeze(&all(&|i| self.hide.points[i][k]), o);
            squeeze(&all(&|i| self.hide.normals[i][k]), o);
            squeeze(&all(&|i| self.colors[i][k]), o);
        }
        for k in 0..2 {
            squeeze(&all(&|i| self.uv[i][k]), o);
        }
        for i in 0..self.uv.len() {
            let (b, w) = self.hide.bones[i];
            o.extend(b);
            o.extend(w.map(|w| (w * 255.0).round() as u8));
            o.extend(self.kinds[i].map(|v| v as u8));
        }
    }

    fn read(r: &mut In) -> Option<Self> {
        let (seed, size, chin) = (r.word()?, r.num()?, r.vec()?);
        let count = r.word()? as usize;
        let triangles: Vec<[u32; 3]> = r.take(count.checked_mul(9)?)?.chunks_exact(9).map(|t| [0, 3, 6].map(|k| u32::from_le_bytes([t[k], t[k + 1], t[k + 2], 0]))).collect();
        let lists = (0..11).map(|_| spread(&mut r.0)).collect::<Option<Vec<_>>>()?;
        let n = lists[0].len();
        (lists.iter().all(|l| l.len() == n) && triangles.iter().flatten().all(|i| (*i as usize) < n)).then_some(())?;
        let three = |k: usize| (0..n).map(|i| Vec3::new(lists[k][i], lists[k + 3][i], lists[k + 6][i])).collect::<Vec<_>>();
        let last = r.take(n * 10)?;
        let joints = Plan::camel(0).bones.len() as u8;
        let bones: Vec<_> = last
            .chunks_exact(10)
            .map(|b| {
                let w = [4, 5, 6, 7].map(|k| f32::from(b[k]));
                let sum: f32 = w.iter().sum::<f32>().max(1.0);
                ([b[0], b[1], b[2], b[3]], w.map(|w| w / sum))
            })
            .collect();
        bones.iter().all(|b| b.0.iter().all(|b| *b < joints)).then_some(())?;
        Some(Self {
            seed,
            size,
            chin,
            hide: Hide { points: three(0), normals: three(1), bones },
            colors: three(2).iter().map(|c| c.to_array()).collect(),
            uv: (0..n).map(|i| [lists[9][i], lists[10][i]]).collect(),
            kinds: last.chunks_exact(10).map(|b| [f32::from(b[8]), f32::from(b[9])]).collect(),
            triangles,
        })
    }

    pub fn plan(&self) -> Plan {
        let mut p = Plan::camel(u64::from(self.seed));
        p.scale(self.size);
        p
    }

    /// Skin and saddle in a pose of the walker's.
    pub fn show(&self, t: &mut Things, plan: &Plan, pose: &[(Quat, Vec3)], seed: f32) {
        let base = t.vertices.len() as u32;
        self.hide.posed(&plan.bones, pose, |i, p, n| {
            let (c, k) = (self.colors[i], self.kinds[i]);
            t.vertices.push(ThingVertex { pos: p.to_array(), normal: n.to_array(), uv: self.uv[i], color: [c[0], c[1], c[2], 0.0], kind: [k[0], k[1], seed, 0.0] });
        });
        t.indices.extend(self.triangles.iter().flatten().map(|i| i + base));
    }

    /// A point of the standing camel, on the given bone of a moving one.
    pub fn on(&self, plan: &Plan, pose: &[(Quat, Vec3)], b: usize, p: Vec3) -> Vec3 {
        pose[b].1 + pose[b].0 * (p - plan.bones[b].head)
    }
}

impl Stable {
    pub fn bytes(&self) -> Vec<u8> {
        let mut o = Vec::new();
        word(&mut o, self.mounts.len());
        self.mounts.iter().for_each(|m| m.bytes(&mut o));
        vec(&mut o, self.seat);
        self.grips.iter().for_each(|g| vec(&mut o, *g));
        o.extend(self.rider.bytes());
        o
    }

    /// `None` if the file is not whole.
    pub fn read(file: &[u8]) -> Option<Self> {
        let mut r = In(file);
        let mounts = (0..r.word()?.min(16)).map(|_| Mount::read(&mut r)).collect::<Option<Vec<_>>>()?;
        (!mounts.is_empty()).then_some(())?;
        Some(Self { mounts, seat: r.vec()?, grips: [r.vec()?, r.vec()?], rider: Puppet::read(r.0)? })
    }
}

/// The clothes and skin of a rider at one moment.
#[derive(Clone, Debug)]
pub struct Seated {
    pub beat: f32,
    skin: Vec<Vec3>,
    normals: Vec<Vec3>,
    cloak: (Vec<Vec3>, Vec<Vec3>),
    head: (Vec<Vec3>, Vec<Vec3>),
    cord: Vec<Vec3>,
}

impl Seated {
    pub fn of(p: &Puppet, beat: f32) -> Self {
        let two = |s: &Sheet| (s.points.clone(), s.normals.clone());
        Self { beat, skin: p.skin.clone(), normals: p.skin_normals.clone(), cloak: two(&p.cloak_now), head: two(&p.head_now), cord: p.cord_now.clone() }
    }

    /// `cut` is where the uv, colours and triangles come from.
    pub fn show(&self, t: &mut Things, cut: &Puppet, cloak: [f32; 3], scarf: [f32; 3], turn: Quat, at: Vec3) {
        let mut put = |points: &[Vec3], normals: &[Vec3], triangles: &[[u32; 3]], look: &dyn Fn(usize) -> ([f32; 2], [f32; 3], [f32; 4])| {
            let base = t.vertices.len() as u32;
            for (i, (p, n)) in points.iter().zip(normals).enumerate() {
                let (uv, c, kind) = look(i);
                t.vertices.push(ThingVertex { pos: (turn * *p + at).to_array(), normal: (turn * *n).to_array(), uv, color: [c[0], c[1], c[2], 0.0], kind });
            }
            t.indices.extend(triangles.iter().flatten().map(|i| i + base));
        };
        put(&self.skin, &self.normals, &cut.triangles, &|i| (cut.on_body(i), cut.colors[i], [kind::PERSON, 0.0, 0.0, 0.0]));
        put(&self.cloak.0, &self.cloak.1, &cut.cloak_now.triangles, &|i| (cut.cloak_now.uv[i], cloak, [kind::CLOTH, 8.0, 0.13, 0.0]));
        put(&self.head.0, &self.head.1, &cut.head_now.triangles, &|i| (cut.head_now.uv[i], scarf, [kind::CLOTH, 8.0, 0.53, 0.0]));
        let line: Vec<Vec3> = self.cord.iter().map(|p| turn * *p + at).collect();
        for up in [-0.0065, 0.0065] {
            super::tube(t, &line, Vec3::Y * up, 0.0075, true, kind::DARK);
        }
    }
}

/// Reins from the hands to the chin, which sag when the neck comes back.
pub fn reins(t: &mut Things, from: [Vec3; 2], chin: Vec3, long: f32) {
    for a in from {
        let far = a.distance(chin);
        let sag = ((long * long - far * far).max(0.0) * 0.375).sqrt().min(0.5);
        let line: Vec<Vec3> = (0..=14).map(|k| { let f = k as f32 / 14.0; a.lerp(chin, f) - Vec3::Y * 4.0 * sag * f * (1.0 - f) * 0.5 }).collect();
        super::tube(t, &line, Vec3::ZERO, 0.007, false, kind::ROPE);
    }
}

/// Turn and place of the chest against a standing camel, for whoever sits on it.
pub fn chest(plan: &Plan, pose: &[(Quat, Vec3)]) -> (Quat, Vec3) {
    let (turn, start) = pose[bone::CHEST];
    (turn, start - turn * plan.bones[bone::CHEST].head)
}

/// The rider's part of the stride, 0 to 1: they answer the camel's back a little late.
pub fn late(w: &Walker) -> f32 {
    (w.phase - 0.06).rem_euclid(1.0)
}
