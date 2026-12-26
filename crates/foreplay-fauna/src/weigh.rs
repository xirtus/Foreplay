//! What an animal is without its coat: weighed, and measured with a tape.
//!
//! A body that was fitted to the outline of its fur, and furred after that, is
//! too thick, and nobody can see it under the fur. A scale can.

use crate::flesh::{each, field};
use crate::plan::{Flesh, Plan, bone};
use bevy_math::{Vec3, vec3};

/// A slice through the body, square to its length, in metres.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tape {
    pub deep: f32,
    pub wide: f32,
    /// What a tape round it reads.
    pub round: f32,
}

/// The bare body: skin, and what is in it.
#[derive(Clone, Copy, Debug)]
pub struct Weighed {
    /// A litre inside the skin is a kilogram.
    pub kg: f32,
    /// Of that: trunk with tail, neck with head, all four legs.
    pub trunk: f32,
    pub fore: f32,
    pub legs: f32,
    /// Behind the elbows, in front of the hind legs, and half way up the neck.
    pub chest: Tape,
    pub belly: Tape,
    pub neck: Tape,
    /// Across the cheeks, where the head is widest.
    pub cheeks: f32,
    /// Highest point of the back over the front legs.
    pub height: f32,
    /// From the front of the head to the root of the tail, along the bones.
    pub length: f32,
}

/// The body cut at `at`, square to `along`: from the middle out to the skin all
/// round, a tape's way, which bridges what is hollow.
fn slice(flesh: &[Flesh], at: Vec3, along: Vec3, reach: f32) -> Tape {
    let along = along.normalize();
    let up = (Vec3::Y - along * along.y).normalize();
    let side = up.cross(along).normalize();
    // The middle of what is there, straight up and down.
    let on = |t: f32| field(flesh, at + up * t) < 0.0;
    let step = reach / 400.0;
    let end = |way: f32| {
        let far = (0..400)
            .map(|k| way * step * k as f32)
            .take_while(|t| on(*t));
        far.last().unwrap_or(0.0)
    };
    let mid = at + up * 0.5 * (end(1.0) + end(-1.0));
    let mut rim: Vec<[f32; 2]> = (0..96)
        .map(|k| {
            let (s, c) = (k as f32 / 96.0 * std::f32::consts::TAU).sin_cos();
            let way = side * c + up * s;
            let far = (0..400)
                .map(|k| step * k as f32)
                .take_while(|t| field(flesh, mid + way * *t) < 0.0);
            let far = far.last().unwrap_or(0.0);
            [far * c, far * s]
        })
        .collect();
    let span = |i: usize| {
        let of = |f: fn(f32, f32) -> f32| rim.iter().map(|p| p[i]).reduce(f).unwrap_or(0.0);
        of(f32::max) - of(f32::min)
    };
    let (wide, deep) = (span(0), span(1));
    // The tape lies on the outermost points only.
    rim.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let turn = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let half = |points: &mut dyn Iterator<Item = [f32; 2]>| {
        let mut hull: Vec<[f32; 2]> = Vec::new();
        for p in points {
            while hull.len() > 1 && turn(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
                hull.pop();
            }
            hull.push(p);
        }
        hull.windows(2)
            .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
            .sum::<f32>()
    };
    let round = half(&mut rim.iter().copied()) + half(&mut rim.iter().rev().copied());
    Tape { deep, wide, round }
}

impl Plan {
    /// Weigh the bare animal and measure it, `cells` steps along its length:
    /// 120 are right to one in a hundred.
    #[must_use]
    pub fn weighed(&self, cells: usize) -> Weighed {
        let ends = || self.bones.iter().flat_map(|b| [b.head, b.tail]);
        let low = ends().fold(Vec3::MAX, Vec3::min);
        let high = ends().fold(Vec3::MIN, Vec3::max);
        // All flesh there is, and not a tail's length of air around it.
        let of = |f: &Flesh| {
            let r = Vec3::splat(f.ra.max(f.rb) * f.wide.abs().max(1.0) + 0.5 * f.soft.abs());
            (f.a.min(f.b) - r, f.a.max(f.b) + r)
        };
        let low = self.flesh.iter().fold(low, |l, f| l.min(of(f).0));
        let high = self.flesh.iter().fold(high, |h, f| h.max(of(f).1));
        let cell = (high - low).max_element() / cells as f32;
        let n = ((high - low) / cell).ceil().as_uvec3();
        let leg = |b: usize| (bone::LEGS..self.bones.len()).contains(&b);
        let parts = each(n.z as usize, |z| {
            let mut kg = [0u32; 3];
            for y in 0..n.y {
                for x in 0..n.x {
                    let p = low + (vec3(x as f32, y as f32, z as f32) + 0.5) * cell;
                    if self.outside(p) >= 0.0 {
                        continue;
                    }
                    let near = self
                        .flesh
                        .iter()
                        .min_by(|a, b| a.distance(p).total_cmp(&b.distance(p)));
                    let on = near.map_or(0, |f| f.bone);
                    let part = if leg(on) {
                        2
                    } else {
                        usize::from((bone::NECK..=bone::EAR_R).contains(&on))
                    };
                    kg[part] += 1;
                }
            }
            kg
        });
        let litre = cell.powi(3) * 1000.0;
        let sum = |i: usize| parts.iter().map(|p| p[i] as f32).sum::<f32>() * litre;
        let (trunk, fore, legs) = (sum(0), sum(1), sum(2));
        let b = &self.bones;
        let trunk_only: Vec<Flesh> = self
            .flesh
            .iter()
            .filter(|f| !leg(f.bone))
            .copied()
            .collect();
        let hip = b[self.legs[2].upper].head;
        let elbow = b[self.legs[0].lower].head;
        let long = (elbow.z - hip.z).abs();
        let spine = |z: f32| {
            let on = [bone::PELVIS, bone::LOIN, bone::CHEST].map(|k| b[k]);
            let near = on.iter().map(|b| {
                let t = ((z - b.head.z) / (b.tail.z - b.head.z)).clamp(0.0, 1.0);
                b.head.lerp(b.tail, t)
            });
            let near = near.min_by(|p, q| (p.z - z).abs().total_cmp(&(q.z - z).abs()));
            // Well inside the body, under the bone.
            near.unwrap_or_default().with_z(z) - Vec3::Y * 0.10 * long
        };
        let reach = 0.9 * long;
        let chest = slice(&trunk_only, spine(elbow.z - 0.08 * long), Vec3::Z, reach);
        let belly = slice(&trunk_only, spine(hip.z + 0.36 * long), Vec3::Z, reach);
        let (from, to) = (b[bone::NECK].head, b[bone::NAPE].tail);
        let neck = slice(&trunk_only, b[bone::NECK].tail, to - from, reach);
        let head = b[bone::HEAD];
        let face: Vec<Flesh> = self
            .flesh
            .iter()
            .filter(|f| f.bone == bone::HEAD)
            .copied()
            .collect();
        let cheeks = (0..24)
            .map(|k| {
                slice(
                    &face,
                    head.head.lerp(head.tail, 0.05 + 0.85 * k as f32 / 23.0),
                    head.tail - head.head,
                    reach,
                )
                .wide
            })
            .fold(0.0, f32::max);
        let front = elbow.z;
        let height = (0..600)
            .map(|k| k as f32 / 600.0 * high.y)
            .filter(|y| {
                (-6..=6).any(|k| {
                    field(&trunk_only, vec3(0.0, *y, front + 0.02 * long * k as f32)) < 0.0
                })
            })
            .fold(0.0, f32::max);
        let length = [
            bone::PELVIS,
            bone::LOIN,
            bone::CHEST,
            bone::NECK,
            bone::NAPE,
            bone::HEAD,
        ]
        .map(|k| b[k].head.distance(b[k].tail))
        .iter()
        .sum();
        Weighed {
            kg: trunk + fore + legs,
            trunk,
            fore,
            legs,
            chest,
            belly,
            neck,
            cheeks,
            height,
            length,
        }
    }
}
