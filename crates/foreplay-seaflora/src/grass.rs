// SPDX-License-Identifier: MPL-2.0
//! Sea grass: tufts of true flowering plants. A shoot is a short sheath with a few straps in it,
//! the youngest in the middle; old straps carry a white crust from the tip down, turn brown, and
//! have bites taken out of them by parrotfish.
use crate::mesh::{Path, SeaMesh, SeaVertex, Skin};
use crate::rng::{Rng, wander};
use crate::{Dial, SeaLod, Style};
use bevy_math::Vec3;
use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug)]
pub struct Species {
    pub shoots: usize,
    pub leaves: [f32; 2],
    /// Metres.
    pub spread: f32,
    pub length: [f32; 2],
    pub width: [f32; 2],
    /// Radians a leaf leans out where it starts, and how much more it curves over its length.
    pub lean: f32,
    pub arch: f32,
    /// How much crust an old leaf carries, 0 to 1.
    pub crust: f32,
    pub green: Vec3,
}

/// *Thalassia testudinum*.
pub const TURTLE: Species = Species {
    shoots: 7,
    leaves: [3.0, 5.4],
    spread: 0.13,
    length: [0.22, 0.50],
    width: [0.0085, 0.0130],
    lean: 0.34,
    arch: 2.3,
    crust: 0.55,
    green: Vec3::new(0.056, 0.092, 0.011),
};

/// *Syringodium filiforme*, whose leaves are round.
pub const MANATEE: Species = Species {
    shoots: 14,
    leaves: [1.6, 2.6],
    spread: 0.12,
    length: [0.26, 0.50],
    width: [0.0016, 0.0022],
    lean: 0.10,
    arch: 1.0,
    crust: 0.35,
    green: Vec3::new(0.055, 0.105, 0.018),
};

struct Leaf {
    root: Vec3,
    heading: f32,
    length: f32,
    width: f32,
    lean: f32,
    soft: f32,
    arch: f32,
    twist: f32,
    wave: u32,
    age: f32,
    phase: f32,
    bite: Option<(f32, f32, f32)>,
    /// Which leaves a coarser level keeps first.
    rank: f32,
    tint: f32,
}

fn leaves(s: &Species, style: &Style, seed: u64) -> Vec<Leaf> {
    let mut rng = Rng::new(seed ^ 0x5EA6_4A55);
    let mut all = Vec::new();
    let shoots = style.many(s.shoots, Dial::Fullness);
    let open = style.times(Dial::Spread);
    let soft = style.times(Dial::Softness);
    for shoot in 0..shoots {
        // shoots stand along a runner in the sand, not in a ring
        let a = shoot as f32 * 2.4 + rng.range(-0.5, 0.5);
        let r =
            s.spread * open * ((shoot as f32 + 0.4) / shoots as f32).sqrt() * rng.range(0.75, 1.2);
        let root = Vec3::new(a.cos() * r, 0.0, a.sin() * r);
        let faces = rng.range(0.0, TAU);
        let n = rng.range(s.leaves[0], s.leaves[1]).round() as usize;
        let vigour = rng.range(0.78, 1.1);
        for k in 0..n {
            // leaves stand in two rows, left and right; the oldest are outermost
            let old = k as f32 / (n - 1).max(1) as f32;
            let heading = faces + if k % 2 == 0 { 0.0 } else { TAU * 0.5 } + rng.range(-0.45, 0.45);
            let young = if old < 0.2 { rng.range(0.45, 0.8) } else { 1.0 };
            let age = style.aged((old * 0.75 + rng.range(-0.25, 0.25)).clamp(0.0, 0.95));
            let bitten = rng.f() < 0.22 + 0.3 * age;
            let bite = (
                rng.range(0.35, 0.85),
                if rng.f() < 0.5 { -1.0 } else { 1.0 },
                rng.range(0.3, 0.75),
            );
            all.push(Leaf {
                root: root + Vec3::new(heading.cos(), 0.0, heading.sin()) * (0.002 + 0.004 * old),
                heading,
                length: rng.range(s.length[0], s.length[1])
                    * vigour
                    * young
                    * style.times(Dial::Length),
                width: rng.range(s.width[0], s.width[1])
                    * (0.8 + 0.2 * young)
                    * style.times(Dial::Width),
                lean: s.lean * open * (0.3 + 1.6 * old) * rng.range(0.6, 1.4),
                soft,
                arch: s.arch * soft * (0.35 + 1.1 * old) * rng.range(0.4, 1.5),
                twist: rng.gauss() * 2.6,
                wave: rng.next_u64() as u32,
                age,
                phase: rng.range(0.0, TAU),
                bite: bitten.then_some(bite),
                rank: rng.f(),
                tint: rng.range(0.8, 1.22),
            });
        }
    }
    all
}

#[must_use]
pub fn grow(s: &Species, style: &Style, seed: u64, lod: SeaLod) -> SeaMesh {
    let mut all = leaves(s, style, seed);
    let count = all.len();
    // fewer leaves further off, each a little wider, so that the tuft covers as much
    let (keep, rows, wider) = lod.pick([
        (count, 22, 1.0),
        (count, 10, 1.0),
        (count.min(style.many(15, Dial::Fullness)), 4, 1.5),
        (count.min(style.many(6, Dial::Fullness)), 2, 2.9),
    ]);
    all.sort_by(|a, b| a.rank.total_cmp(&b.rank));
    all.truncate(keep);
    let mut mesh = SeaMesh::default();
    for leaf in &all {
        strap(&mut mesh, s, leaf, rows, wider, lod);
    }
    mesh
}

fn strap(mesh: &mut SeaMesh, s: &Species, leaf: &Leaf, rows: usize, wider: f32, lod: SeaLod) {
    let out = Vec3::new(leaf.heading.cos(), 0.0, leaf.heading.sin());
    let along = Vec3::Y * leaf.lean.cos() + out * leaf.lean.sin();
    let side = Vec3::Y.cross(out);
    let path = Path::walk(
        leaf.root - Vec3::Y * 0.01,
        along,
        side,
        leaf.length,
        24,
        |t| {
            // it arches over more towards the tip, where it is thin and heavy with crust
            // and it is limp: the water leaves slow bends in it, forward and sideways
            let soft = leaf.soft * (0.4 + t);
            Vec3::new(
                -leaf.arch * 2.0 * t + 1.9 * soft * wander(t * 3.2, leaf.wave),
                0.35 * soft * wander(t * 2.6, leaf.wave ^ 5),
                leaf.twist * t + 1.5 * wander(t * 2.0, leaf.wave ^ 9),
            ) / leaf.length
        },
    );
    let sheath = Vec3::new(0.17, 0.16, 0.09);
    let brown = Vec3::new(0.105, 0.052, 0.018);
    let crust = Vec3::new(0.27, 0.24, 0.155);
    let mut before = [0; 2];
    for r in 0..=rows {
        // rows stand closer at the round tip
        // and the last three draw the round end itself
        let end = 0.9 * leaf.width / leaf.length;
        let t = match rows - r {
            0 => 1.0,
            1 if rows > 4 => 1.0 - 0.12 * end,
            2 if rows > 4 => 1.0 - 0.42 * end,
            left if rows > 4 => (1.0 - end) * (1.0 - (left - 3) as f32 / (rows - 3) as f32),
            left => 1.0 - left as f32 / rows as f32,
        };
        let at = path.at(t);
        let tip = ((1.0 - t) * leaf.length / leaf.width / 0.8 + 0.06).min(1.0);
        let round = (1.0 - (1.0 - tip) * (1.0 - tip)).max(0.0).sqrt();
        let half = leaf.width * 0.5 * wider * (0.72 + 0.28 * (t * 6.0).min(1.0));
        let old = (leaf.age * (t * 1.35 + 0.05)).clamp(0.0, 0.95);
        let dead = ((leaf.age - 0.55) * 2.2 * (t - 0.45) * 2.0).clamp(0.0, 1.0);
        let mut color = s.green * leaf.tint * (0.45 + 0.95 * t);
        // no two leaves are one green: yellow where it is thin, olive and rust with age
        let hue = 0.5 + 0.5 * wander(leaf.phase * 9.0, 4);
        color *= Vec3::new(0.75 + 0.75 * hue, 1.0, 1.35 - 0.7 * hue);
        color = color.lerp(Vec3::new(0.085, 0.060, 0.014), 0.75 * leaf.age * t);
        color = sheath.lerp(color, (t * 7.0).min(1.0));
        color = color.lerp(brown, dead * 0.85);
        color = color.lerp(crust, (old * old * s.crust * 0.55).min(1.0));
        let mut edge = [half * round; 2];
        if let Some((where_, which, deep)) = leaf.bite.filter(|_| lod <= SeaLod::Near) {
            let d =
                (t - where_) * leaf.length / (0.011 * if lod == SeaLod::Hero { 1.0 } else { 1.7 });
            if d.abs() < 1.0 {
                edge[usize::from(which > 0.0)] *= 1.0 - deep * 1.6 * (1.0 - d * d).sqrt();
            }
        }
        let aside = (at.point - leaf.root).with_y(0.0).length();
        // the strap is a shallow gutter: its two rims look a little outward
        let first = [-1.0_f32, 1.0].map(|u| {
            let e = edge[usize::from(u > 0.0)];
            mesh.put(SeaVertex {
                position: (at.point + at.side * (u * e)).to_array(),
                normal: (at.face + at.side * (u * 0.35)).normalize().to_array(),
                color: color.extend(0.62 * (1.0 - old * 0.6)).to_array(),
                look: [
                    t * leaf.length,
                    u * e,
                    f32::from(Skin::Strap as u8) + old,
                    0.0,
                ],
                sway: [
                    t * leaf.length,
                    2.9 * at.point.y.max(0.0),
                    leaf.heading,
                    0.035 * leaf.length * t * t,
                ],
                // it bends as an upright line would, and carries its own curves along
                hold: [leaf.root.x, at.point.y, leaf.root.z, aside],
            })
        });
        if r > 0 {
            mesh.quad(before[0], before[1], first[1], first[0]);
        }
        before = first;
    }
}
